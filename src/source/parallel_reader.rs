//! Bounded, deterministic parallel file decoding.
//!
//! Workers may decode different files concurrently, but every file owns a
//! one-slot channel and the consumer drains those channels in input order.
//! This keeps row order stable and caps decoded data at one queued batch plus
//! one current batch per active reader instead of collecting whole files.

use std::collections::VecDeque;
use std::sync::{mpsc, Arc, Mutex};

use arrow::record_batch::RecordBatch;

pub type BatchIter = Box<dyn Iterator<Item = anyhow::Result<RecordBatch>>>;

enum FileMessage {
    Batch(anyhow::Result<RecordBatch>),
    Done,
}

type Pending = Arc<Mutex<VecDeque<(usize, mpsc::SyncSender<FileMessage>)>>>;

pub struct OrderedParallelBatches {
    receivers: Vec<mpsc::Receiver<FileMessage>>,
    current: usize,
    pending: Pending,
}

impl OrderedParallelBatches {
    fn cancel(&mut self) {
        // Stop new claims before releasing workers blocked on a full channel.
        self.pending.lock().unwrap().clear();
        self.receivers.clear();
    }
}

impl Drop for OrderedParallelBatches {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl Iterator for OrderedParallelBatches {
    type Item = anyhow::Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(rx) = self.receivers.get(self.current) {
            let error = match rx.recv() {
                Ok(FileMessage::Batch(Ok(batch))) => return Some(Ok(batch)),
                Ok(FileMessage::Batch(Err(error))) => error,
                Ok(FileMessage::Done) => {
                    self.current += 1;
                    continue;
                }
                Err(_) => anyhow::anyhow!(
                    "parallel reader disconnected before completing file {}",
                    self.current + 1
                ),
            };
            self.cancel();
            return Some(Err(error));
        }
        None
    }
}

/// Decode up to `threads` independent files concurrently while yielding their
/// batches in the original file and row order. Each active file may hold one
/// current and one queued Arrow batch.
pub fn ordered_parallel_batches(
    n_files: usize,
    threads: usize,
    open: impl Fn(usize) -> anyhow::Result<BatchIter> + Send + Sync + 'static,
) -> OrderedParallelBatches {
    let mut senders = VecDeque::with_capacity(n_files);
    let mut receivers = Vec::with_capacity(n_files);
    for index in 0..n_files {
        let (tx, rx) = mpsc::sync_channel(1);
        senders.push_back((index, tx));
        receivers.push(rx);
    }
    let pending = Arc::new(Mutex::new(senders));
    let open = Arc::new(open);
    for _ in 0..threads.max(1).min(n_files.max(1)) {
        let pending = Arc::clone(&pending);
        let open = Arc::clone(&open);
        std::thread::spawn(move || loop {
            // Release the lock before opening or decoding. A panic drops the
            // only sender for this file even if other workers are blocked.
            let job = pending.lock().unwrap().pop_front();
            let Some((index, tx)) = job else {
                return;
            };
            match open(index) {
                Ok(iter) => {
                    for batch in iter {
                        let failed = batch.is_err();
                        if tx.send(FileMessage::Batch(batch)).is_err() || failed {
                            return;
                        }
                    }
                }
                Err(error) => {
                    let _ = tx.send(FileMessage::Batch(Err(error)));
                    return;
                }
            }
            if tx.send(FileMessage::Done).is_err() {
                return;
            }
        });
    }
    OrderedParallelBatches {
        receivers,
        current: 0,
        pending,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Schema;
    use std::time::Duration;

    const TIMEOUT: Duration = Duration::from_secs(5);

    fn batch() -> RecordBatch {
        RecordBatch::new_empty(Arc::new(Schema::empty()))
    }

    fn check_worker_panic(during_open: bool) {
        let (ready, events) = mpsc::channel();
        let open = move |index: usize| -> anyhow::Result<BatchIter> {
            if index == 0 {
                assert!(!during_open, "open panic");
                let first = std::iter::once(Ok(batch()));
                let fail = std::iter::once_with(|| -> anyhow::Result<RecordBatch> {
                    panic!("decode panic")
                });
                return Ok(Box::new(first.chain(fail)));
            }
            // The second worker cannot finish until the consumer drops its
            // receiver. Keeping a shared sender for file 0 would deadlock.
            let ready = ready.clone();
            Ok(Box::new((0..2).map(move |i| {
                if i == 1 {
                    ready.send(index).unwrap();
                }
                Ok(batch())
            })))
        };
        let mut batches = ordered_parallel_batches(4, 2, open);
        assert_eq!(events.recv_timeout(TIMEOUT).unwrap(), 1);
        let (finished, result) = mpsc::channel();
        std::thread::spawn(move || {
            if !during_open {
                batches.next().unwrap().unwrap();
            }
            let error = batches.next().unwrap().unwrap_err();
            assert!(error.to_string().contains("file 1"));
            assert!(batches.next().is_none());
            finished.send(batches).unwrap();
        });
        // Keep the iterator alive to verify failure itself cancels the work.
        let _batches = result.recv_timeout(TIMEOUT).expect("reader stalled");
        assert_eq!(
            events.recv_timeout(TIMEOUT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn panic_opening_file_does_not_deadlock() {
        check_worker_panic(true);
    }

    #[test]
    fn panic_decoding_after_batch_does_not_deadlock() {
        check_worker_panic(false);
    }

    #[test]
    fn premature_eof_is_terminal() {
        let (tx, rx) = mpsc::sync_channel(1);
        drop(tx);
        let mut batches = OrderedParallelBatches {
            receivers: vec![rx],
            current: 0,
            pending: Arc::default(),
        };
        let error = batches.next().unwrap().unwrap_err();
        assert!(error.to_string().contains("disconnected"));
        assert!(batches.next().is_none());
    }

    #[test]
    fn consumer_drop_stops_pending_files() {
        let (opened, events) = mpsc::channel();
        let batches = ordered_parallel_batches(4, 1, move |index| {
            opened.send(index).unwrap();
            Ok(Box::new(std::iter::repeat_with(|| Ok(batch()))))
        });
        assert_eq!(events.recv_timeout(TIMEOUT).unwrap(), 0);
        drop(batches);
        assert_eq!(
            events.recv_timeout(TIMEOUT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }
}
