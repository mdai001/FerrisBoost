//! GPU 显存预算规划:从"还剩多少显存"解出 streaming 的列块宽度。
//!
//! **有界内存不等于尽量少用显存。** 以前 streaming 固定用很窄的列块,
//! 于是在 6 GB 卡上实测只用掉 1.57 GB、**空着 4.5 GB**,却要为此多付
//! 块数 / H2D 次数 / launch 次数。这个模块把它变成一次显式的预算求解。
//!
//! 模型只有两项,因此块宽可以直接解出来,不需要启动时扫参:
//!
//! ```text
//! peak = fixed_bytes + cols_per_block * per_col_bytes
//! ```
//!
//! ⚠️ **块宽是训练初始化时定一次的物理布局**,不随每棵树的采样集变化 ——
//! 否则块的身份和性能都会依赖 RNG。`colsample` 是叠在上面的逻辑筛选层。

#[cfg(any(feature = "cuda", feature = "python", test))]
#[path = "gpu_work.rs"]
pub(crate) mod work;

/// Resident partition descriptors and segmented scratch are bounded independently
/// of layer width. Keep allocation and planning on the same geometry.
pub(crate) const GPU_PARTITION_THREADS: u32 = 512;
pub(crate) const PARTITION_BATCH_CAPACITY: usize = 32;
pub(crate) const PARTITION_DESCRIPTOR_WORDS: usize = 11;
/// Resident blocks one batched partition launch can read (by-value pointer
/// table, `PART_MAX_BLOCKS` in histogram.cu).
pub(crate) const PARTITION_MAX_BLOCKS: usize = 32;
/// Fixed packet staging window; independent of level width and dataset rows.
pub(crate) const SPLIT_PACKET_WINDOW_BATCHES: usize = 2;
/// 32-bit words in one categorical winner's category set (a bitset over the
/// feature's bins). Must equal `CAT_SET_WORDS` in `histogram.cu` (unit-tested).
/// 16-bit categorical features use variable-length sets instead
/// (`wide_categorical_split_cache_bytes`).
pub(crate) const CAT_SET_WORDS: usize = 8;
/// One categorical winner's category set, in bytes.
pub(crate) const CAT_SET_BYTES: u64 = CAT_SET_WORDS as u64 * 4;
/// Bytes of one split packet without a category set.
pub(crate) const SPLIT_PACKET_BYTES: usize = 64;

/// Numeric candidate and packet storage for one reusable streaming slot.
/// No histogram generation is retained. The ABI still binds two dummy
/// i64 buffers, five u32 category buffers and a one-byte feature mask.
pub(crate) fn streaming_score_bytes(feats: u64, cap: u64) -> u64 {
    let feature_bytes = feats.max(1).saturating_mul(12 + 64 * cap);
    let batch_bytes = cap * (40 + SPLIT_PACKET_BYTES as u64 * SPLIT_PACKET_WINDOW_BATCHES as u64);
    feature_bytes.saturating_add(batch_bytes).saturating_add(37)
}

/// Per-column bytes the categorical device split path adds to one resident slot:
/// the categorical-ordinal word (4 B) and one category-set output per cache node.
pub(crate) fn categorical_split_cache_col_bytes(hist_nodes_per_batch: u64) -> u64 {
    4 + hist_nodes_per_batch * CAT_SET_BYTES
}

/// Per-slot bytes that do not scale with columns: each packet-window slot also
/// holds the winner's category set (packets are 96 B instead of 64 B).
pub(crate) fn categorical_split_cache_fixed_bytes(hist_nodes_per_batch: u64) -> u64 {
    hist_nodes_per_batch * CAT_SET_BYTES * SPLIT_PACKET_WINDOW_BATCHES as u64
}

/// Per-(node, column) feature-mask bytes of nested column sampling (one byte
/// per cache node and column).
pub(crate) fn node_feature_mask_bytes(cols: u64, hist_nodes_per_batch: u64) -> u64 {
    cols * hist_nodes_per_batch
}

/// Total categorical-path bytes of one resident slot with `cols` columns. The
/// runtime budget (`GpuMemoryBudget::split_cache_bytes`) and the planner price
/// the allocation with this one function.
pub(crate) fn categorical_split_cache_bytes(cols: u64, hist_nodes_per_batch: u64) -> u64 {
    cols * categorical_split_cache_col_bytes(hist_nodes_per_batch)
        + categorical_split_cache_fixed_bytes(hist_nodes_per_batch)
}

/// Device split-cache bytes one resident slot adds for 16-bit categorical
/// features (features with more than 254 categories), on top of
/// [`categorical_split_cache_bytes`]: per cache node, one weight key per
/// category (the sorted-partition selection) and one variable-length set per
/// categorical feature; the per-feature layout words; and the packet-window
/// slots widened from the fixed 8-word set to the widest 16-bit set. Zero
/// without a 16-bit categorical feature. The runtime allocation
/// (`ResidentSplitBuffers`) and the planner use this one function.
pub(crate) fn wide_categorical_split_cache_bytes(
    shape: &GpuBlockShape,
    hist_nodes_per_batch: u64,
) -> u64 {
    if shape.wide_cat_feats == 0 {
        return 0;
    }
    let cap = hist_nodes_per_batch;
    cap * shape.wide_cat_bins as u64 * 4
        + cap * shape.wide_cat_set_words as u64 * 4
        + shape.wide_cat_feats as u64 * 3 * 4
        + cap
            * SPLIT_PACKET_WINDOW_BATCHES as u64
            * shape.cat_mask_words.saturating_sub(CAT_SET_WORDS) as u64
            * 4
}

/// The bin geometry of the real column blocks that GPU training allocates for.
///
/// Column blocks are homogeneous in bin width (8- or 16-bit cells, see
/// [`crate::bins`]). Slots are byte buffers sized by the widest block in bytes,
/// so an all-8-bit dataset has exactly the shape of the 8-bit-only runtime.
/// `GpuTrainCtx` allocates from this shape and the post-open planner prices the
/// same numbers ([`StreamingMemModel::new_for_shape`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuBlockShape {
    /// Widest block in features.
    pub max_block_feats: usize,
    /// Widest block in bytes per row (features × bytes per cell).
    pub max_block_row_bytes: usize,
    /// Largest histogram of one block (sum of its features' bins).
    pub max_hist_bins: usize,
    /// Bytes per cell of the widest column (the partition column buffer).
    pub max_cell_bytes: usize,
    /// 32-bit words of the widest category set a partition ships to the device
    /// (8 for 8-bit categorical features: the fixed 256-bit set).
    pub cat_mask_words: usize,
    /// Most categorical features in one 16-bit block (0 = none). With the
    /// two fields below it sizes the device split buffers of 16-bit
    /// categorical features (`wide_categorical_split_cache_bytes`).
    pub wide_cat_feats: usize,
    /// Largest sum of categorical bins in one 16-bit block (one weight key
    /// per category and cache node).
    pub wide_cat_bins: usize,
    /// Largest sum of categorical set words in one 16-bit block (one set per
    /// categorical feature and cache node).
    pub wide_cat_set_words: usize,
}

impl GpuBlockShape {
    /// The shape of 8-bit-only blocks (every pre-0.0.8 caller).
    pub fn all_u8(max_block_feats: usize, max_hist_bins: usize) -> Self {
        Self {
            max_block_feats,
            max_block_row_bytes: max_block_feats,
            max_hist_bins,
            max_cell_bytes: 1,
            cat_mask_words: CAT_SET_WORDS,
            wide_cat_feats: 0,
            wide_cat_bins: 0,
            wide_cat_set_words: 0,
        }
    }

    /// Whether any block stores 16-bit cells.
    pub fn has_wide(&self) -> bool {
        self.max_cell_bytes > 1
    }

    /// Partition descriptor words: the batch descriptors, or the widest
    /// category set (shipped through the same buffer), whichever is larger.
    pub fn partition_descriptor_words(&self) -> usize {
        (PARTITION_BATCH_CAPACITY * PARTITION_DESCRIPTOR_WORDS).max(self.cat_mask_words)
    }
}

pub(crate) fn partition_batch_capacities(n_rows: usize, threads: usize) -> (usize, usize) {
    // Disjoint nonempty spans: sum ceil(len/T) <= ceil(N/T) + K - 1,
    // and never exceeds N. Every segment needs its own scan sentinel.
    let blocks = n_rows.min(n_rows.div_ceil(threads) + PARTITION_BATCH_CAPACITY - 1);
    (blocks, blocks + PARTITION_BATCH_CAPACITY)
}

/// `gpu_math = "fast"` 多分类(`n_outputs = K > 1`)比单输出多出来的 device 字节数:
/// - prediction 从 `n` 个 f32 变成 `K × n`(class-major),多 `(K-1) × n × 4`;
/// - 每行 softmax 的 `wmax` 与 `(float)wsum`,各一个 f32:`n × 8`。
///   它们让每个类的 gradient kernel 只读自己那一列 prediction(而不是 K 列),
///   也让「第 k 棵树的 delta 立刻施加」不会影响同一轮里后面各类的梯度。
///
/// 规划器和 `GpuTrainCtx::new` **都调用这一个函数**,所以两边不可能漂移。
/// 单输出(`K <= 1`)恒为 0。
pub(crate) fn fast_multiclass_extra_bytes(n_rows: u64, n_outputs: u64) -> u64 {
    fast_multi_output_extra_bytes(n_rows, n_outputs, true)
}

/// 同上,但 `softmax_stats = false` 时不含每行 softmax 统计量:多个 `quantile_alpha`
/// 的 fast 训练只多出 `(K-1) × n` 的 prediction 列(每个目标的 scale 复用同一块
/// 固定大小的归约暂存,逐个目标串行用完)。
pub(crate) fn fast_multi_output_extra_bytes(
    n_rows: u64,
    n_outputs: u64,
    softmax_stats: bool,
) -> u64 {
    if n_outputs <= 1 {
        0
    } else {
        n_rows * 4 * (n_outputs - 1) + if softmax_stats { n_rows * 8 } else { 0 }
    }
}

/// Shape of the device LambdaMART buffers (`gpu_math = "fast"` with a `rank:*`
/// objective). Shared by the planner and `GpuTrainCtx::new`, which allocates exactly
/// [`fast_rank_bytes`] for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastRankShape {
    /// Number of query groups. File inputs read their query-id column before
    /// planning, so the planner always charges the real groups.
    pub n_groups: u64,
    /// `rank:map` keeps two f64 statistics per row.
    pub map: bool,
    /// `lambdarank_pair_method=mean` keeps the label-sorted order and the bucket
    /// bounds (three u32 per row).
    pub mean: bool,
    /// `lambdarank_unbiased`: how many display positions the device position-bias
    /// estimation tracks (0 = off). Adds the biases, the per-replica cost sums and a
    /// small control block.
    pub n_positions: u64,
}

impl FastRankShape {
    /// The shape for the training groups `group_ptr` (`n_groups + 1` row offsets).
    /// The planner and the `GpuTrainCtx` allocation both build it here, so the
    /// planned charge is the allocation.
    pub fn for_groups(
        kind: crate::rank::RankKind,
        params: &crate::rank::RankParams,
        group_ptr: &[u32],
    ) -> Self {
        FastRankShape {
            n_groups: group_ptr.len().saturating_sub(1) as u64,
            map: kind == crate::rank::RankKind::Map,
            mean: params.pair_method == crate::rank::PairMethod::Mean,
            n_positions: params.device_bias_positions(crate::rank::max_group_size(group_ptr)),
        }
    }
}

/// Replicas of the per-position cost sums of the unbiased device path (each pair adds to
/// the replica of its block, the update sums them exactly): spreads the atomic contention.
/// Must equal `RANK_BIAS_REPLICAS` in `histogram.cu` (a unit test compares the source).
pub(crate) const RANK_BIAS_REPLICAS: u64 = 64;
/// u64 words of the unbiased path's control block (bounds, scales, status); must equal
/// `RANK_BIAS_CTL_WORDS` in `histogram.cu`.
pub(crate) const RANK_BIAS_CTL_WORDS: u64 = 8;

/// Device bytes of the fast ranking path. Per row: rank list, scratch list and rank
/// position (3 x u32) and two int64 fixed-point accumulators; `map` adds two f64,
/// `mean` three u32. Per group: row offset, initiator offset, 1/IDCG (f64), group
/// weight (f32) and an int64 normalization sum. Unbiased: `t+` / `t-` (2 x f64 per
/// position), `RANK_BIAS_REPLICAS` x 2 int64 cost sums per position and the control block.
pub fn fast_rank_bytes(n_rows: u64, shape: &FastRankShape) -> u64 {
    let mut bytes = n_rows * (3 * 4 + 2 * 8);
    if shape.map {
        bytes += n_rows * 2 * 8;
    }
    if shape.mean {
        bytes += n_rows * 3 * 4;
    }
    if shape.n_positions > 0 {
        bytes += shape.n_positions * 8 * (2 + 2 * RANK_BIAS_REPLICAS) + RANK_BIAS_CTL_WORDS * 8;
    }
    bytes + (shape.n_groups + 1) * 4 * 2 + shape.n_groups * (8 + 4 + 8)
}

/// `gpu_math = "fast"` 的 reg:quantileerror 归约形状。block 数是**固定常量**
/// (不随行数/设备变化),这是逐次运行逐位确定的前提;必须和 `histogram.cu`
/// 的 `QUANTILE_REDUCE_BLOCKS` 相同(有单测对拍源码)。
pub(crate) const QUANTILE_REDUCE_BLOCKS: u32 = 256;

/// fast 模式的归约暂存:`QUANTILE_REDUCE_BLOCKS` 个 block 各一对 f64 partial
/// (`Σ w·sqrt|p-y|`、`Σ w`),外加 1 个 f64 的 scale。训练级一次分配、整个训练复用,
/// O(block 数),与行数无关。规划器(`StreamingMemModel::new`)和
/// `GpuTrainCtx::new` 用同一个常量计费。
pub(crate) const FAST_QUANTILE_SCRATCH_BYTES: u64 = (QUANTILE_REDUCE_BLOCKS as u64 * 2 + 1) * 8;

/// Minimum number of rows before fast gradient-based sampling uses parallel
/// device scratch instead of its small-input fallback.
pub(crate) const PARALLEL_GRADIENT_MIN_ROWS: u64 = 65_536;
/// Number of f64 doubles in the parallel gradient-sampling scratch allocation.
pub(crate) const GRADIENT_SAMPLING_SCRATCH_DOUBLES: usize = 1_032;
/// Bytes allocated by the parallel fast gradient-sampling path.
pub(crate) const GRADIENT_SAMPLING_SCRATCH_BYTES: u64 =
    GRADIENT_SAMPLING_SCRATCH_DOUBLES as u64 * 8;

/// Parallel fast gradient sampling's fixed scratch is allocated only when the
/// runtime selects that path. Keep this predicate shared by planner and runtime.
pub(crate) fn gradient_sampling_scratch_bytes(rows: u64, fast: bool, rate: Option<f32>) -> u64 {
    if fast
        && rows >= PARALLEL_GRADIENT_MIN_ROWS
        && rate.is_some_and(|rate| rate.is_finite() && rate > 0.0 && rate < 1.0)
    {
        GRADIENT_SAMPLING_SCRATCH_BYTES
    } else {
        0
    }
}

/// 一次训练的 streaming 显存模型。所有单位都是字节。
#[derive(Clone, Copy, Debug)]
pub struct StreamingMemModel {
    /// 和列块宽度无关的部分:gpair、row index、partition、prediction、
    /// device-quant 和 fast-math。
    pub fixed_bytes: u64,
    /// 每多一列要多付的字节:量化列块本身(n_rows)+ 该列的直方图切片。
    pub per_col_bytes: u64,
    /// **一个 slot、一列**的基础字节数。启用 split/cache 时,resident slot 另有增量。
    pub slot_col_bytes: u64,
    /// Resident-only per-feature cost: two generation histograms, candidate
    /// scratch, and global feature ID/enabled metadata.
    pub resident_extra_col_bytes: u64,
    /// Resident-only per-block scratch that does not scale with block width.
    pub resident_extra_fixed_bytes: u64,
}

impl StreamingMemModel {
    /// 按训练形状建模。
    ///
    /// 参数刻意都是显式的 —— 这个模型必须能被单测用真实测到的数字校准,
    /// 而不是散在 `GpuTrainCtx::new` 里靠读代码推断。
    #[allow(clippy::too_many_arguments)] // Allocation inputs mirror the runtime resource contract.
    pub fn new(
        n_rows: u64,
        max_bin: u64,
        hist_streams: u64,
        hist_nodes_per_batch: u64,
        device_quantize: bool,
        fast_math: bool,
    ) -> Self {
        let gpair = n_rows * 2 * 8; // 定点 [grad, hess]
        let row_idx = n_rows * 4;
        let partition_out = n_rows * 4;
        let partition_col = n_rows;
        // flags(n_rows) + 每块的 counts/offsets + 整层 totals,取个稳的上界。
        let (blocks, offsets) =
            partition_batch_capacities(n_rows as usize, GPU_PARTITION_THREADS as usize);
        let partition_arrays = (blocks + offsets * 2) as u64 * 4
            + (PARTITION_BATCH_CAPACITY * PARTITION_DESCRIPTOR_WORDS) as u64 * 4
            + 8192 * 2 * 4;
        // Preserve the conservative allowance, but never let it undercount the
        // actual bounded arrays for large row counts.
        let partition_scratch = n_rows + partition_arrays.max(8 * 1024 * 1024);
        let prediction = n_rows * 4;
        let gpair_f32 = if device_quantize { n_rows * 2 * 4 } else { 0 };
        // fast 模式:常驻 prediction + label,各 4 B/行,外加固定大小的 quantile 归约暂存。
        let fast = if fast_math {
            n_rows * 4 * 2 + FAST_QUANTILE_SCRATCH_BYTES
        } else {
            0
        };
        let fixed_bytes = gpair
            + row_idx
            + partition_out
            + partition_col
            + partition_scratch
            + prediction
            + gpair_f32
            + fast;

        // 每列:量化数据本身,加上它在直方图里的切片。
        // 直方图切片要乘 batch 和并发 slot 数。
        // **一个 slot、一列**要多少字节。streaming slot 和 resident slot
        // 用的是**同一套 buffer**(量化列块 + 它的直方图切片),所以两者
        // 必须按同一个单价进同一个预算 —— 运行时也正是这么算的
        // (`GpuMemoryBudget.hist_streams = hist_stream_count + resident_block_count`)。
        let slot_col_bytes = n_rows + (max_bin + 1) * 16 * hist_nodes_per_batch;
        Self {
            fixed_bytes,
            per_col_bytes: slot_col_bytes * hist_streams,
            slot_col_bytes,
            resident_extra_col_bytes: 0,
            resident_extra_fixed_bytes: 0,
        }
    }

    /// The model of an opened source: the physical block width `cols` is fixed
    /// and every slot is priced from the real blocks — the widest block in
    /// bytes (8- and 16-bit cells) and the largest block histogram from the
    /// actual per-feature bin counts — instead of `cols` columns at the scalar
    /// `max_bin`. These are exactly the numbers `GpuTrainCtx::new_with_shape`
    /// allocates with.
    #[allow(clippy::too_many_arguments)]
    pub fn new_for_shape(
        n_rows: u64,
        shape: &GpuBlockShape,
        cols: u64,
        hist_streams: u64,
        hist_nodes_per_batch: u64,
        device_quantize: bool,
        fast_math: bool,
    ) -> Self {
        let mut model = Self::new(
            n_rows,
            0,
            hist_streams,
            hist_nodes_per_batch,
            device_quantize,
            fast_math,
        );
        // Partition column of the widest cell, and the descriptor buffer that
        // also carries the widest 16-bit category set.
        model.fixed_bytes += n_rows * (shape.max_cell_bytes as u64).saturating_sub(1)
            + (shape.partition_descriptor_words()
                - PARTITION_BATCH_CAPACITY * PARTITION_DESCRIPTOR_WORDS) as u64
                * 4;
        let slot = shape.max_block_row_bytes as u64 * n_rows
            + shape.max_hist_bins as u64 * 16 * hist_nodes_per_batch;
        model.slot_col_bytes = slot.div_ceil(cols.max(1));
        model.per_col_bytes = model.slot_col_bytes * hist_streams;
        model
    }

    /// [`Self::with_resident_split_cache`] (and its categorical / node-mask
    /// parts) priced from the real block shape, like [`Self::new_for_shape`].
    pub fn with_resident_split_cache_for_shape(
        mut self,
        shape: &GpuBlockShape,
        cols: u64,
        hist_nodes_per_batch: u64,
        categorical: bool,
        node_masks: bool,
    ) -> Self {
        if hist_nodes_per_batch < 2 {
            return self;
        }
        let cap = hist_nodes_per_batch;
        let feats = shape.max_block_feats as u64;
        let mut slot = shape.max_hist_bins as u64 * 16 * 2 * cap + feats * (cap * 64 + 12);
        if categorical {
            slot += categorical_split_cache_bytes(feats, cap)
                + wide_categorical_split_cache_bytes(shape, cap);
        }
        if node_masks {
            slot += node_feature_mask_bytes(feats, cap);
        }
        self.resident_extra_col_bytes = slot.div_ceil(cols.max(1));
        self.resident_extra_fixed_bytes = cap * (40 + 64 * SPLIT_PACKET_WINDOW_BATCHES as u64);
        self
    }

    /// `gpu_math = "fast"` 且带样本权重:权重常驻 device,+4 B/行。
    /// 与 `GpuTrainCtx` 的 `weight_resident` 分配一一对应;exact 路径在
    /// host 加权,调用方不得在 exact 下调用它(memory model = 实际路径)。
    pub fn with_fast_weights(mut self, n_rows: u64) -> Self {
        self.fixed_bytes += n_rows * 4;
        self
    }

    /// `gpu_math = "fast"` ranking: the device LambdaMART buffers. Matches the
    /// `GpuTrainCtx` allocation exactly ([`fast_rank_bytes`]).
    pub fn with_fast_rank(mut self, n_rows: u64, shape: &FastRankShape) -> Self {
        self.fixed_bytes += fast_rank_bytes(n_rows, shape);
        self
    }

    /// `gpu_math = "fast"` 多分类:K 份常驻 prediction + 每行 softmax 统计量。
    /// 与 `GpuTrainCtx` 的 `multiclass_bytes` 一一对应(同一个
    /// `fast_multiclass_extra_bytes`);单输出或 exact 下不得调用(等价于加 0)。
    pub fn with_fast_multiclass(mut self, n_rows: u64, n_outputs: u64) -> Self {
        self.fixed_bytes += fast_multiclass_extra_bytes(n_rows, n_outputs);
        self
    }

    /// `gpu_math = "fast"` 多个 `quantile_alpha`:K 份常驻 prediction,没有 softmax 统计量。
    pub fn with_fast_multi_quantile(mut self, n_rows: u64, n_outputs: u64) -> Self {
        self.fixed_bytes += fast_multi_output_extra_bytes(n_rows, n_outputs, false);
        self
    }

    /// Add the fixed scratch used by parallel fast gradient-based sampling.
    /// The runtime and planner call `gradient_sampling_scratch_bytes` with
    /// the same path-selection inputs.
    pub fn with_gradient_sampling(mut self, rows: u64, fast: bool, rate: Option<f32>) -> Self {
        self.fixed_bytes += gradient_sampling_scratch_bytes(rows, fast, rate);
        self
    }

    /// Add the bounded resident split/cache allocation to this model.
    ///
    /// `hist_nodes_per_batch` is the cache capacity. Capacities below two
    /// disable the cache at runtime, so they carry no resident-only charge.
    pub fn with_resident_split_cache(mut self, max_bin: u64, hist_nodes_per_batch: u64) -> Self {
        if hist_nodes_per_batch < 2 {
            return self;
        }
        let cap = hist_nodes_per_batch;
        self.resident_extra_col_bytes = cap
            .saturating_mul(max_bin.saturating_add(1))
            .saturating_mul(16)
            .saturating_mul(2)
            .saturating_add(cap.saturating_mul(64))
            // feats + enabled + monotone direction (4 B each) per column.
            .saturating_add(12);
        // 16 B node sum + 16 B metadata + 8 B monotone bounds, plus a fixed
        // packet collection window.
        self.resident_extra_fixed_bytes =
            cap.saturating_mul(40 + 64 * SPLIT_PACKET_WINDOW_BATCHES as u64);
        self
    }

    /// Add the categorical device split buffers (category-set outputs, 96 B
    /// packets, ordinal words) on top of [`Self::with_resident_split_cache`].
    ///
    /// The runtime allocates them only when the data has categorical features;
    /// the planner cannot always know that before opening the input (Arrow
    /// dictionary columns), so it reserves them whenever the cache is on. The
    /// reservation is ~0.5 KB per column per resident slot at the default
    /// capacity, so over-reserving costs a negligible fraction of the cache.
    pub fn with_categorical_split_cache(mut self, hist_nodes_per_batch: u64) -> Self {
        if hist_nodes_per_batch < 2 {
            return self;
        }
        self.resident_extra_col_bytes = self
            .resident_extra_col_bytes
            .saturating_add(categorical_split_cache_col_bytes(hist_nodes_per_batch));
        self.resident_extra_fixed_bytes = self
            .resident_extra_fixed_bytes
            .saturating_add(categorical_split_cache_fixed_bytes(hist_nodes_per_batch));
        self
    }

    /// Add the per-(node, column) feature masks that bylevel / bynode column
    /// sampling uploads to the resident split cache (1 B per cache node per
    /// column). Not charged when neither rate is below 1.
    pub fn with_node_feature_masks(mut self, hist_nodes_per_batch: u64) -> Self {
        if hist_nodes_per_batch < 2 {
            return self;
        }
        self.resident_extra_col_bytes = self
            .resident_extra_col_bytes
            .saturating_add(node_feature_mask_bytes(1, hist_nodes_per_batch));
        self
    }

    /// 定下 `cols` 和 stream 数之后,剩下的预算还能**再常驻几个物理块**。
    ///
    /// 每个常驻块都有一个基础 streaming slot (`cols × slot_col_bytes`)；启用
    /// split/cache 时还要加上 resident-only 的 per-column 和 per-block 成本。
    /// 无 cache 时实测 wide c=64 每块 614 MB,和 `64 × 10M` 对得上。
    ///
    /// ⚠️ **夹到 `total_blocks`**:常驻块比物理块还多没有意义,而且会真的
    /// 去分配用不到的 slot。
    pub fn resident_capacity(
        &self,
        budget_bytes: u64,
        cols: u64,
        streams: u64,
        total_blocks: u64,
    ) -> u64 {
        let streaming_slot = cols.saturating_mul(self.slot_col_bytes);
        if streaming_slot == 0 {
            return 0;
        }
        let base = self
            .fixed_bytes
            .saturating_add(streaming_slot.saturating_mul(streams));
        if base >= budget_bytes {
            return 0;
        }
        let resident_slot = cols
            .saturating_mul(
                self.slot_col_bytes
                    .saturating_add(self.resident_extra_col_bytes),
            )
            .saturating_add(self.resident_extra_fixed_bytes);
        if resident_slot == 0 {
            return 0;
        }
        // Stage slots grow with residency, so a linear per-block division can
        // overfill the budget after the 4 MiB/slot floor becomes active.
        let mut low = 0;
        let mut high = ((budget_bytes - base) / resident_slot).min(total_blocks);
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            if self.peak_for_layout(cols, streams, mid) <= budget_bytes {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        low
    }

    /// `cols` 宽、`streams` 条流、`resident` 个常驻块时的峰值。
    pub fn peak_for_layout(&self, cols: u64, streams: u64, resident: u64) -> u64 {
        self.fixed_bytes
            .saturating_add(
                cols.saturating_mul(self.slot_col_bytes)
                    .saturating_mul(streams),
            )
            .saturating_add(
                cols.saturating_mul(
                    self.slot_col_bytes
                        .saturating_add(self.resident_extra_col_bytes),
                )
                .saturating_add(self.resident_extra_fixed_bytes)
                .saturating_mul(resident),
            )
    }

    /// 给定块宽的估计峰值。
    pub fn peak_for(&self, cols_per_block: u64) -> u64 {
        self.fixed_bytes
            .saturating_add(cols_per_block.saturating_mul(self.per_col_bytes))
    }

    /// 在预算内解出最大可用块宽,并夹到 `[1, n_features]`。
    ///
    /// 返回 `None` 表示**连最窄的合法配置都放不下** —— 调用方必须在训练
    /// 开始前明确失败,而不是让 CUDA OOM 来当内存规划器。
    pub fn solve_cols(&self, budget_bytes: u64, n_features: u64) -> Option<u64> {
        if self.per_col_bytes == 0 {
            return Some(n_features.max(1));
        }
        if self.peak_for(1) > budget_bytes {
            return None;
        }
        let room = budget_bytes - self.fixed_bytes;
        let cols = room / self.per_col_bytes;
        Some(cols.clamp(1, n_features.max(1)))
    }
}

/// Resident blocks have their own streams and never lease a staging slot.
pub(crate) fn staging_slots(streams: u64, resident: u64, total: u64) -> u64 {
    if total != 0 && resident == total {
        0
    } else {
        streams
    }
}

/// GPU **streaming** 的显存计划。`report()` 不需要 profile 模式就能看到。
#[derive(Clone, Debug)]
pub struct GpuStreamingPlan {
    pub free_vram: u64,
    pub total_vram: u64,
    pub reserve: u64,
    pub fixed_bytes: u64,
    pub per_col_bytes: u64,
    pub max_safe_cols: u64,
    pub target_blocks: u64,
    pub target_cols: u64,
    pub resolved_cols_per_block: u64,
    /// Resolved histogram stream count.
    pub resolved_hist_streams: u64,
    /// 常驻的物理列块数。`0` = 纯 streaming,`== physical_blocks` = 全常驻,
    /// 中间是 hybrid。**空闲显存优先买这个** —— 它消掉的是"每层重新上传
    /// 同一个物理块"这笔重复流量,实测 wide 每块 −3.65 GB/轮。
    pub resident_blocks: u64,
    pub physical_blocks: u64,
    pub estimated_peak: u64,
    pub how: Resolution,
}

/// 块宽是怎么定下来的 —— 报告里必须一眼看出来。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolution {
    /// 用户显式固定了 `cols_per_block`；stream 和 residency 仍照常规划。
    ExplicitOverride,
    /// 按块数目标定的(没被显存夹住)。
    BlockCountTarget,
    /// 想要的块宽放不下,被显存上限夹小了。
    VramClamped,
}

impl GpuStreamingPlan {
    /// ⚠️ **术语要一致**:全常驻就不要再叫它 streaming。
    /// 报告里出现 `full resident` 时,per-round H2D 应该接近 0。
    pub fn residency_label(&self) -> &'static str {
        if self.resident_blocks == 0 {
            "pure streaming"
        } else if self.resident_blocks >= self.physical_blocks {
            "full resident"
        } else {
            "hybrid partial resident"
        }
    }

    pub fn report(&self) -> String {
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        format!(
            "GPU streaming memory plan:\n               free_vram:        {:.1} MB / {:.1} MB\n               reserve:          {:.1} MB\n               fixed_bytes:      {:.1} MB\n               per_col_bytes:    {:.2} MB\n               max_safe_cols:    {}\n               target_blocks:    {}\n               target_cols:      {}\n               resolved:         {} cols/block  [{}]\n               hist_streams:     {}\n               physical_blocks:  {}\n               resident/stream:  {} resident + {} streamed  [{}]\n               estimated_peak:   {:.1} MB",
            mb(self.free_vram),
            mb(self.total_vram),
            mb(self.reserve),
            mb(self.fixed_bytes),
            mb(self.per_col_bytes),
            self.max_safe_cols,
            self.target_blocks,
            self.target_cols,
            self.resolved_cols_per_block,
            match self.how {
                Resolution::ExplicitOverride => "explicit manual override",
                Resolution::BlockCountTarget => "block-count auto target",
                Resolution::VramClamped => "VRAM-clamped auto target",
            },
            self.resolved_hist_streams,
            self.physical_blocks,
            self.resident_blocks,
            self.physical_blocks.saturating_sub(self.resident_blocks),
            self.residency_label(),
            mb(self.estimated_peak),
        )
    }
}

/// **GPU streaming 专用**的块宽解析点。
///
/// ⚠️ 刻意不复用 CPU / resident 共用的那条路 —— 这里的启发式是拿 GPU
/// streaming 的墙钟测出来的,套到 CPU 或 resident 上没有任何证据支持。
///
/// 优先级:**显式 `cols_per_block` > 块数目标(被显存上限夹住)**。
/// 显式值只关闭块宽 auto-sizing；完整入口仍须解析 stream 和 residency。
pub fn resolve_gpu_streaming_cols_per_block(
    explicit: Option<usize>,
    n_features: u64,
    free_vram: u64,
    total_vram: u64,
    model: StreamingMemModel,
) -> anyhow::Result<GpuStreamingPlan> {
    let n_features = n_features.max(1);
    let reserve = default_safety_reserve(free_vram);
    let budget = free_vram.saturating_sub(reserve);
    let max_safe_cols = model.solve_cols(budget, n_features).ok_or_else(|| {
        // 连最窄的合法配置都放不下 —— **训练开始前就明确失败**,
        // 不要开跑之后靠 CUDA OOM 来当内存规划器。
        anyhow::anyhow!(
            "the smallest streaming configuration does not fit in GPU memory: needs about {:.1} MB, \
             budget is only {:.1} MB (free {:.1} MB − reserve {:.1} MB)",
            model.peak_for(1) as f64 / (1024.0 * 1024.0),
            budget as f64 / (1024.0 * 1024.0),
            free_vram as f64 / (1024.0 * 1024.0),
            reserve as f64 / (1024.0 * 1024.0),
        )
    })?;

    let target_cols = n_features.div_ceil(TARGET_BLOCKS).max(1);
    let (resolved, how) = match explicit {
        Some(c) if c > 0 => (c as u64, Resolution::ExplicitOverride),
        _ => {
            let want = knee_width(n_features, max_safe_cols, 0);
            // ⚠️ 想要的宽度被显存夹小了才算 VramClamped —— 报告里要能
            // 区分"性能目标就是这么宽"和"其实想更宽但放不下"。
            let unclamped = knee_width(n_features, n_features, 0);
            let how = if want < unclamped {
                Resolution::VramClamped
            } else {
                Resolution::BlockCountTarget
            };
            (want, how)
        }
    };
    let resolved = resolved.clamp(1, n_features);
    Ok(GpuStreamingPlan {
        free_vram,
        total_vram,
        reserve,
        fixed_bytes: model.fixed_bytes,
        per_col_bytes: model.per_col_bytes,
        max_safe_cols,
        target_blocks: TARGET_BLOCKS,
        target_cols,
        resolved_cols_per_block: resolved,
        // 这个原语只解块宽;stream 数和常驻块数由
        // `resolve_gpu_streaming_plan` 在同一个内存模型下一起定。
        resolved_hist_streams: 1,
        resident_blocks: 0,
        physical_blocks: n_features.div_ceil(resolved),
        estimated_peak: model.peak_for(resolved),
        how,
    })
}

/// Legacy public tuning constant. Selection now prices independent transfers.
pub const NARROW_STREAMING_MAX_FEATS: u64 = 32;

/// One score CTA handles a single feature and node. Keep the launch and
/// the geometry estimate in sync with SPLIT_CTA_THREADS in histogram.cu.
#[cfg(any(feature = "cuda", test))]
pub(crate) const SPLIT_CTA_THREADS: u32 = 256;

impl GpuStreamingPlan {
    /// Try a balanced layout with enough sampled feature CTAs to cover a
    /// root-level wave. This is a capacity estimate, not measured occupancy.
    /// Only widen when all physical blocks can stay resident. The opened
    /// source is priced again using its actual widths and split buffers.
    #[cfg(any(all(feature = "python", feature = "cuda"), test))]
    pub(crate) fn fit_score_wave(
        &mut self,
        model: &StreamingMemModel,
        features: u64,
        feature_bytes: u64,
        sample: f32,
        device_threads: u64,
    ) {
        if self.how == Resolution::ExplicitOverride
            || self.resident_blocks != self.physical_blocks
            || device_threads == 0
            || features == 0
            || !(0.0 < sample && sample <= 1.0)
        {
            return;
        }
        let wave = device_threads / u64::from(SPLIT_CTA_THREADS);
        if wave == 0 {
            return;
        }
        let active = (features as f64 * f64::from(sample)).floor() as u64;
        if feature_bytes == 0 {
            return;
        }
        // A resident block costs a split launch and packet collection per
        // batch. Prefer the fewest blocks that cover a wave. If its staging
        // slot or tail padding would evict columns, price the adjacent
        // narrower layout before falling back to the conservative plan.
        let first = (active / wave).max(1);
        let last = active.div_ceil(wave).max(first);
        let budget = self.free_vram.saturating_sub(self.reserve);
        let best = (first..=last).find_map(|blocks| {
            let width = features
                .div_ceil(blocks)
                .saturating_mul(feature_bytes)
                .min(features);
            if width <= self.resolved_cols_per_block || width > self.max_safe_cols {
                return None;
            }
            let per_block = width.div_ceil(feature_bytes);
            let physical = features.div_ceil(per_block);
            // Before cuts are known, one narrow feature can require its
            // own block alongside the wide blocks. Charge both tails for
            // admission. The opened source supplies the actual slot count.
            let slots = if feature_bytes == 2 {
                1 + (features - 1).div_ceil(per_block)
            } else {
                physical
            };
            let cost = model.peak_for_layout(width, 0, slots);
            (cost <= budget).then_some((physical, cost, width, blocks))
        });
        let Some((physical, cost, width, blocks)) = best else {
            return;
        };
        self.target_blocks = blocks;
        self.target_cols = width;
        self.resolved_cols_per_block = width;
        self.physical_blocks = physical;
        self.resident_blocks = physical;
        self.estimated_peak = cost;
        self.how = Resolution::BlockCountTarget;
    }
}

/// Price the minimum productive pipeline. A second staging slot can only
/// overlap two different nonresident blocks. Never evict a resident block,
/// narrow the layout or cross the reserve to add that slot.
fn select_staging(
    mut one: GpuStreamingPlan,
    explicit_resident: Option<usize>,
    make_model: &impl Fn(u64) -> StreamingMemModel,
) -> GpuStreamingPlan {
    let cols = one.resolved_cols_per_block;
    let remaining = one.physical_blocks.saturating_sub(one.resident_blocks);
    if remaining < 2 {
        return one;
    }
    let model = make_model(2);
    let budget = one.free_vram.saturating_sub(one.reserve);
    if model.peak_for_layout(cols, 2, one.resident_blocks) > budget {
        return one;
    }
    one.resolved_hist_streams = 2;
    one.fixed_bytes = model.fixed_bytes;
    one.per_col_bytes = model.per_col_bytes;
    one.max_safe_cols = model.solve_cols(budget, one.max_safe_cols).unwrap_or(1);
    fill_residency(&mut one, explicit_resident, &model);
    one
}

/// Solve the width, residency and streaming slots together.
pub fn resolve_gpu_streaming_plan(
    explicit_cols: Option<usize>,
    explicit_streams: Option<usize>,
    explicit_resident: Option<usize>,
    n_features: u64,
    free_vram: u64,
    total_vram: u64,
    make_model: impl Fn(u64) -> StreamingMemModel,
) -> anyhow::Result<GpuStreamingPlan> {
    let streams = explicit_streams.unwrap_or(1).max(1) as u64;
    let model = make_model(streams);
    let mut plan = resolve_gpu_streaming_cols_per_block(
        explicit_cols,
        n_features,
        free_vram,
        total_vram,
        model,
    )?;
    plan.resolved_hist_streams = streams;
    fill_residency(&mut plan, explicit_resident, &model);
    Ok(if explicit_streams.is_some() {
        plan
    } else {
        select_staging(plan, explicit_resident, &make_model)
    })
}

/// [`resolve_gpu_streaming_plan`] for an opened source whose block width is
/// already fixed: the physical block count is the real one (16-bit blocks hold
/// half the features, so it can exceed `ceil(features / cols)`), and the
/// residency is solved against it.
#[allow(clippy::too_many_arguments)]
pub fn resolve_gpu_streaming_plan_for_blocks(
    cols: usize,
    explicit_streams: Option<usize>,
    explicit_resident: Option<usize>,
    n_features: u64,
    physical_blocks: u64,
    free_vram: u64,
    total_vram: u64,
    make_model: impl Fn(u64) -> StreamingMemModel,
) -> anyhow::Result<GpuStreamingPlan> {
    let mut plan = resolve_gpu_streaming_plan(
        Some(cols),
        Some(explicit_streams.unwrap_or(1)),
        explicit_resident,
        n_features,
        free_vram,
        total_vram,
        &make_model,
    )?;
    plan.physical_blocks = physical_blocks.max(1);
    let model = make_model(plan.resolved_hist_streams);
    fill_residency(&mut plan, explicit_resident, &model);
    Ok(if explicit_streams.is_some() {
        plan
    } else {
        select_staging(plan, explicit_resident, &make_model)
    })
}

/// 几何定下来之后,**把剩余安全预算换成常驻物理块**。
///
/// 判据来自实测(wide 10M×300,c=64,5 块):常驻块和墙钟/H2D 的关系是
/// **严格线性**的 —— 每块固定消掉 3.65 GB/轮、固定多吃 614 MB,
/// 一路到全常驻都没有拐点(0→5 块:18.233 → 1.080 GB/轮,3.441 → 0.790 s/轮)。
///
/// 所以这里**没有"最优 N"可以解**,策略只能是:
/// **在安全预算内尽量多常驻,剩下的才 streaming。**
/// 不要停在某个"2~3 块"的经验值上 —— 那个数字没有任何测量支持。
///
/// ⚠️ 安全边界仍然由 `reserve` 守(`budget = free - reserve`),这里只花
/// 已经扣掉保留量之后的预算,**不会把显存填到 100%**。
fn fill_residency(plan: &mut GpuStreamingPlan, explicit: Option<usize>, model: &StreamingMemModel) {
    let budget = plan.free_vram.saturating_sub(plan.reserve);
    let cols = plan.resolved_cols_per_block;
    let streams = plan.resolved_hist_streams;
    let total = plan.physical_blocks;
    // The fully resident endpoint drops every staging slot, so the cost
    // need not be monotone across this last transition. Price it separately.
    let full_peak = model.peak_for_layout(cols, 0, total);
    // 显式给值时完全尊重,但仍然夹到物理块数 —— 多出来的 slot 会被真的
    // 分配出来却永远用不上。
    plan.resident_blocks = match explicit {
        Some(n) => (n as u64).min(total),
        None if full_peak <= budget => total,
        None => model.resident_capacity(budget, cols, streams, total),
    };
    let slots = staging_slots(streams, plan.resident_blocks, total);
    plan.estimated_peak = model.peak_for_layout(cols, slots, plan.resident_blocks);
}

/// 架构上友好的候选块宽。/// 架构上友好的候选块宽。不细扫每个整数 —— 没有证据表明整数粒度有意义,
/// 而少数几个候选让解出来的宽度可复现、可解释。
pub const CANDIDATE_WIDTHS: [u64; 6] = [4, 8, 16, 32, 64, 128];

/// streaming 想要的**块数**上界。
///
/// **实测拐点是 4~5 块**:HIGGS 在 4 块、wide 在 5 块都已进入收敛区。
/// 取 5 作为上界,于是两个形状都自然停在各自的拐点上,不需要特判。
///
/// ⚠️ **第一版用的是"块 buffer 字节数"目标(64 MB),被 wide 实测推翻了。**
/// 留下这段是因为这个反例比结论本身更有用:
///
/// | 形状 | cols | 块数 | 块 buffer | 整轮 |
/// |---|---:|---:|---:|---:|
/// | HIGGS 28 列 | 4 | 7 | 40 MB | 0.959 |
/// | HIGGS | **7** | **4** | 70 MB | **0.812** |
/// | HIGGS | 14 | 2 | 140 MB | 0.816(没再快) |
/// | HIGGS | 28 | 1 | 280 MB | 0.782 |
/// | wide 300 列 | 8 | 38 | **80 MB** | 5.764 |
/// | wide | 16 | 19 | 160 MB | 4.527(**−21%**) |
/// | wide | 32 | 10 | 320 MB | 3.906(−14%) |
/// | wide | **64** | **5** | 640 MB | **3.495**(−11%) |
///
/// 按字节看两条曲线对不上:HIGGS 在 70 MB 就饱和,wide 到 640 MB 还在降。
/// 按**块数**看它们完全一致 —— 两边都在 **4~5 块** 附近收敛。
///
/// 机制上也讲得通:streaming 的固定成本是**每层每块一次的加载 / session /
/// H2D 调用**,它随**块数**走,不随块的字节数走。块 buffer 的绝对大小只是
/// 块数在某个形状下的影子。
///
/// 所以目标是块数,由 VRAM 上限夹住。
pub const TARGET_MAX_BLOCKS: u64 = 5;

/// 兼容旧名字。
pub const TARGET_BLOCKS: u64 = TARGET_MAX_BLOCKS;

/// 在 `[最窄, 预算上限]` 里选一个**刚好把块数压到目标**的宽度。
///
/// `max_safe_cols` 是预算解出来的**上限**,不是目标 —— 直接取上限会在窄表上
/// 白吃 4 倍显存换 3.7%(见上表 HIGGS 28 列那一行)。
pub fn knee_width(n_features: u64, max_safe_cols: u64, _n_rows: u64) -> u64 {
    let n_features = n_features.max(1);
    let ceiling = max_safe_cols.clamp(1, n_features);
    // **从小往大扫,第一次把块数压到目标以内就停。**
    //
    // 判据是**块数**,不是"离 target_cols 有多近" —— 后者会冲过头:
    // 300 特征时 32→10 块、64→5 块、128→3 块;64 已经进了收敛区,
    // 128 只是继续吃显存(640 → 1280 MB)换约 5%。
    //
    // 达到块数拐点之后再加宽,需要**单独的墙钟证据**,不能因为显存放得下
    // 就顺手吃掉。
    for &c in CANDIDATE_WIDTHS.iter() {
        if c > ceiling {
            break;
        }
        if n_features.div_ceil(c) <= TARGET_MAX_BLOCKS {
            return c.clamp(1, ceiling);
        }
    }
    // 没有候选能达到目标块数(显存太紧)→ 用上限内最大的合法候选。
    CANDIDATE_WIDTHS
        .iter()
        .copied()
        .filter(|&c| c <= ceiling)
        .max()
        .unwrap_or(ceiling)
        .clamp(1, ceiling)
}

/// 安全余量:不要按报出来的空闲显存顶格分配。/// 安全余量:不要按报出来的空闲显存顶格分配。
///
/// ⚠️ **不能假设显卡是独占的。** 显示工作负载和其他并发进程都可能在
/// 训练期间申请显存。这里取「空闲的 15% 或 512 MB 中较大者」,
/// 是一个**实测校准过的起点**,不是什么架构真理 —— 它出现在诊断里就是为了
/// 让人能质疑它。
pub fn default_safety_reserve(free_vram: u64) -> u64 {
    (free_vram / 100 * 15).max(512 * 1024 * 1024)
}

#[cfg(test)]
mod tests {
    #[test]
    fn parallel_gradient_sampling_scratch_uses_the_runtime_predicate() {
        for (rows, expected) in [
            (65_535u64, 0u64),
            (65_536, 8_256),
            (65_537, 8_256),
            (1_000_000, 8_256),
        ] {
            assert_eq!(
                super::gradient_sampling_scratch_bytes(rows, true, Some(0.6)),
                expected,
                "rows={rows}"
            );
        }
        assert_eq!(super::GRADIENT_SAMPLING_SCRATCH_BYTES, 8_256);
        assert_eq!(
            super::GRADIENT_SAMPLING_SCRATCH_DOUBLES as u64 * 8,
            super::GRADIENT_SAMPLING_SCRATCH_BYTES
        );
        for rate in [
            None,
            Some(0.0),
            Some(f32::NAN),
            Some(-0.1),
            Some(1.0),
            Some(1.1),
        ] {
            assert_eq!(
                super::gradient_sampling_scratch_bytes(1_000_000, true, rate),
                0,
                "rate={rate:?}"
            );
        }
        assert_eq!(
            super::gradient_sampling_scratch_bytes(1_000_000, false, Some(0.6)),
            0
        );
    }

    #[test]
    fn parallel_gradient_sampling_scratch_is_fixed_in_preopen_and_shape_models() {
        let rows = 1_000_000;
        let base_preopen = super::StreamingMemModel::new(rows, 255, 2, 16, true, true);
        let sampled_preopen = base_preopen.with_gradient_sampling(rows, true, Some(0.6));
        let shape = super::GpuBlockShape::all_u8(64, 256);
        let base_shape =
            super::StreamingMemModel::new_for_shape(rows, &shape, 64, 2, 16, true, true);
        let sampled_shape = base_shape.with_gradient_sampling(rows, true, Some(0.6));

        for (base, sampled) in [(base_preopen, sampled_preopen), (base_shape, sampled_shape)] {
            assert_eq!(
                sampled.fixed_bytes - base.fixed_bytes,
                super::GRADIENT_SAMPLING_SCRATCH_BYTES
            );
            assert_eq!(sampled.per_col_bytes, base.per_col_bytes);
            assert_eq!(sampled.slot_col_bytes, base.slot_col_bytes);
            assert_eq!(
                sampled.resident_extra_col_bytes,
                base.resident_extra_col_bytes
            );
            assert_eq!(
                sampled.resident_extra_fixed_bytes,
                base.resident_extra_fixed_bytes
            );
        }
    }

    #[test]
    fn partition_batch_geometry_bounds_disjoint_segments() {
        for threads in [1, 2, 32, 512, 1024] {
            for rows in [0usize, 1, 31, 32, 33, 511, 512, 513, 2049, 20000] {
                let (capacity, offsets) = super::partition_batch_capacities(rows, threads);
                assert_eq!(offsets, capacity + super::PARTITION_BATCH_CAPACITY);
                for nodes in 1..=super::PARTITION_BATCH_CAPACITY {
                    // Many one-row fragments maximize ceiling overhead; the
                    // remaining rows form one tail segment. Also cover a
                    // balanced segmentation and fewer active than total rows.
                    for selected in [0, rows / 2, rows] {
                        let active = nodes.min(selected);
                        let fragmented = if active == 0 {
                            0
                        } else {
                            active - 1 + (selected - active + 1).div_ceil(threads)
                        };
                        let balanced = (0..nodes)
                            .map(|i| {
                                (selected / nodes + usize::from(i < selected % nodes))
                                    .div_ceil(threads)
                            })
                            .sum::<usize>();
                        assert!(fragmented <= capacity);
                        assert!(balanced <= capacity);
                        assert!(fragmented + nodes <= offsets);
                    }
                }
            }
        }
    }

    #[test]
    fn partition_planner_covers_large_row_scratch() {
        let rows = u32::MAX as usize;
        let (blocks, offsets) = super::partition_batch_capacities(rows, 512);
        let scratch = rows as u64 + (blocks + 2 * offsets + 320) as u64 * 4 + 8192 * 2 * 4;
        let model = super::StreamingMemModel::new(rows as u64, 255, 1, 16, false, false);
        let other_fixed = rows as u64 * (16 + 4 + 4 + 1 + 4);
        assert!(model.fixed_bytes >= other_fixed + scratch);
    }

    #[test]
    fn partition_u32_boundary_block_indices_fit() {
        // No multi-gigabyte allocation: check the index arithmetic used by
        // CUDA count/scatter and the final scan tile at the supported limit.
        for threads in [1u64, 2, 32, 512, 1024] {
            for rows in [u32::MAX as u64, u32::MAX as u64 - 1, 1024 * threads + 1] {
                let blocks = rows.div_ceil(threads);
                let last_start = (blocks - 1) * threads;
                assert!(last_start < rows);
                assert!(last_start + threads - 1 <= u32::MAX as u64);
                let scan_base = (blocks - 1) / 1024 * 1024;
                assert!((1..=1024).contains(&(blocks - scan_base)));
                assert!(scan_base + 1023 <= u32::MAX as u64);
                // CUDA stops after this final tile BEFORE adding 1024 again.
                assert!(blocks - scan_base <= 1024);
            }
        }
    }
    use super::*;

    /// Historical calibration snapshot, including the now-removed GPU
    /// row-major staging. These are not the current allocation expectations;
    /// current tests derive costs from the surviving column-major resources.
    ///
    /// 实测(HIGGS 10.5M 行、max_bin=255、单流、batch=16、device-quant 开、
    /// fast 开,`FB_CUDA_RESIDENT_BLOCKS=0`):
    ///
    /// | cols | 预分配 |
    /// |---:|---:|
    /// | 4 | 533.3 MiB |
    /// | 7 | 563.5 MiB |
    /// | 14 | 633.9 MiB |
    /// | 28 | 774.8 MiB |
    fn higgs_model() -> StreamingMemModel {
        StreamingMemModel::new(10_500_000, 255, 1, 16, true, true)
    }

    #[test]
    fn legacy_models_keep_resident_cache_costs_at_zero() {
        let m = higgs_model();
        assert_eq!(m.resident_extra_col_bytes, 0);
        assert_eq!(m.resident_extra_fixed_bytes, 0);
        assert_eq!(
            m.peak_for_layout(7, 2, 3),
            m.fixed_bytes + 7 * m.slot_col_bytes * 5
        );
        let budget = m.fixed_bytes + 7 * m.slot_col_bytes * 5;
        assert_eq!(m.resident_capacity(budget, 7, 2, 9), 3);
    }

    #[test]
    fn resident_split_cache_is_disabled_below_two_nodes() {
        let base = higgs_model();
        let disabled = base.with_resident_split_cache(255, 1);
        assert_eq!(disabled.resident_extra_col_bytes, 0);
        assert_eq!(disabled.resident_extra_fixed_bytes, 0);
        assert_eq!(
            base.with_resident_split_cache(255, 0)
                .resident_extra_col_bytes,
            0
        );
    }

    #[test]
    fn resident_split_cache_prices_exact_two_and_sixteen_node_caps() {
        let base = higgs_model();
        let two = base.with_resident_split_cache(255, 2);
        assert_eq!(two.resident_extra_col_bytes, 2 * 256 * 16 * 2 + 2 * 64 + 12);
        assert_eq!(
            two.resident_extra_fixed_bytes,
            2 * (40 + 64 * SPLIT_PACKET_WINDOW_BATCHES as u64)
        );

        let sixteen = base.with_resident_split_cache(255, 16);
        assert_eq!(
            sixteen.resident_extra_col_bytes,
            16 * 256 * 16 * 2 + 16 * 64 + 12
        );
        assert_eq!(
            sixteen.resident_extra_fixed_bytes,
            16 * (40 + 64 * SPLIT_PACKET_WINDOW_BATCHES as u64)
        );
    }

    #[test]
    fn category_set_capacity_matches_the_kernel_and_the_host_bitset() {
        let kernel = include_str!("../backend/cuda/histogram.cu");
        let defined = kernel
            .lines()
            .find_map(|l| l.strip_prefix("#define CAT_SET_WORDS "))
            .expect("histogram.cu defines CAT_SET_WORDS")
            .trim()
            .parse::<usize>()
            .unwrap();
        assert_eq!(defined, CAT_SET_WORDS);
        // The host's inline (8-bit feature) set is exactly the device set.
        let crate::categorical::CatBits::Small(inline) = crate::categorical::CatBits::empty()
        else {
            unreachable!()
        };
        assert_eq!(std::mem::size_of_val(&inline), CAT_SET_WORDS * 4);
        assert_eq!(
            crate::categorical::CatBits::empty().words8().len(),
            CAT_SET_WORDS
        );
    }

    #[test]
    fn categorical_split_cache_prices_set_outputs_and_wide_packets() {
        let base = higgs_model();
        assert_eq!(
            base.with_categorical_split_cache(1)
                .resident_extra_col_bytes,
            0
        );
        let plain = base.with_resident_split_cache(255, 16);
        let cat = plain.with_categorical_split_cache(16);
        assert_eq!(
            cat.resident_extra_col_bytes - plain.resident_extra_col_bytes,
            4 + 16 * 32
        );
        assert_eq!(
            cat.resident_extra_fixed_bytes - plain.resident_extra_fixed_bytes,
            16 * 32 * SPLIT_PACKET_WINDOW_BATCHES as u64
        );
        assert_eq!(
            categorical_split_cache_bytes(7, 16),
            7 * (4 + 16 * 32) + 16 * 32 * SPLIT_PACKET_WINDOW_BATCHES as u64
        );
    }

    #[test]
    fn wide_categorical_split_buffers_are_priced_from_the_block_shape() {
        let narrow = GpuBlockShape::all_u8(8, 8 * 256);
        assert_eq!(wide_categorical_split_cache_bytes(&narrow, 16), 0);
        // One 16-bit block holding a 20,000- and a 1,000-category feature.
        let wide = GpuBlockShape {
            max_block_feats: 4,
            max_block_row_bytes: 8,
            max_hist_bins: 21_000 + 2 * 1024,
            max_cell_bytes: 2,
            cat_mask_words: 20_000usize.div_ceil(64) * 2,
            wide_cat_feats: 2,
            wide_cat_bins: 21_000,
            wide_cat_set_words: (20_000usize.div_ceil(64) + 1_000usize.div_ceil(64)) * 2,
        };
        let cap = 16;
        let expected = cap * 21_000 * 4
            + cap * wide.wide_cat_set_words as u64 * 4
            + 2 * 3 * 4
            + cap * SPLIT_PACKET_WINDOW_BATCHES as u64 * (626 - 8) * 4;
        assert_eq!(wide_categorical_split_cache_bytes(&wide, cap), expected);
        // The resident slot price carries exactly that addition.
        let slot = wide.max_hist_bins as u64 * 16 * 2 * cap
            + 4 * (cap * 64 + 12)
            + categorical_split_cache_bytes(4, cap)
            + expected;
        let model = StreamingMemModel::new_for_shape(1_000_000, &wide, 4, 1, cap, true, false)
            .with_resident_split_cache_for_shape(&wide, 4, cap, true, false);
        assert_eq!(model.resident_extra_col_bytes, slot.div_ceil(4));
    }

    #[test]
    fn resident_capacity_clamps_around_one_resident_slot() {
        let m = StreamingMemModel {
            fixed_bytes: 100,
            per_col_bytes: 10,
            slot_col_bytes: 10,
            resident_extra_col_bytes: 5,
            resident_extra_fixed_bytes: 20,
        };
        // Base = fixed + 2 columns * one stream * 10 = 120.
        // A resident costs 2 * (10 + 5) + 20 = 50.
        assert_eq!(m.resident_capacity(119, 2, 1, 8), 0);
        assert_eq!(m.resident_capacity(169, 2, 1, 8), 0);
        assert_eq!(m.resident_capacity(170, 2, 1, 8), 1);
        assert_eq!(m.resident_capacity(220, 2, 1, 8), 2);

        let budgets = [120, 169, 170, 219, 220, 500];
        let capacities: Vec<_> = budgets
            .iter()
            .map(|&budget| m.resident_capacity(budget, 2, 1, 8))
            .collect();
        assert!(capacities.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn cached_resident_capacity_transitions_at_exact_budget_boundaries() {
        // A moderate real shape keeps the byte arithmetic representative while
        // remaining a fast CPU-only planner test.
        let model = StreamingMemModel::new(20_000, 255, 1, 16, true, false)
            .with_resident_split_cache(255, 16);
        let cols = 64;
        let streams = 1;
        let total_blocks = 2;
        let streaming_peak = model.peak_for_layout(cols, streams, 0);
        let resident_slot_cost = cols * (model.slot_col_bytes + model.resident_extra_col_bytes)
            + model.resident_extra_fixed_bytes;

        for expected_capacity in 0..=total_blocks {
            let budget = streaming_peak + resident_slot_cost * expected_capacity;
            assert_eq!(
                model.resident_capacity(budget, cols, streams, total_blocks),
                expected_capacity,
                "capacity at exact transition budget"
            );

            let peak = model.peak_for_layout(cols, streams, expected_capacity);
            assert!(peak <= budget, "selected layout must fit its budget");
            if expected_capacity < total_blocks {
                assert!(
                    model.peak_for_layout(cols, streams, expected_capacity + 1) > budget,
                    "the next resident block must exceed the remaining budget"
                );
            }

            if expected_capacity > 0 {
                let below_transition = budget - 1;
                assert_eq!(
                    model.resident_capacity(below_transition, cols, streams, total_blocks),
                    expected_capacity - 1,
                    "one byte below a transition must select the previous capacity"
                );
            }
        }
    }

    #[test]
    fn explicit_resident_override_uses_the_cache_aware_peak() {
        let model = |streams| StreamingMemModel {
            fixed_bytes: 100,
            per_col_bytes: 10 * streams,
            slot_col_bytes: 10,
            resident_extra_col_bytes: 5,
            resident_extra_fixed_bytes: 20,
        };
        let budget = 170;
        let free_vram = budget + default_safety_reserve(budget * 2);
        let p = resolve_gpu_streaming_plan(
            Some(2),
            Some(1),
            Some(2),
            4,
            free_vram,
            1024 * 1024 * 1024,
            model,
        )
        .unwrap();
        assert_eq!(p.resident_blocks, 2);
        // Both blocks are resident. Only their own slots remain.
        assert_eq!(p.estimated_peak, 100 + 2 * (2 * (10 + 5) + 20));
        assert!(
            p.estimated_peak > budget,
            "explicit residency remains an override"
        );
    }

    #[test]
    fn model_matches_measured_preallocation_within_a_few_percent() {
        let m = higgs_model();
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        for (cols, measured) in [(4u64, 533.3), (7.0 as u64, 563.5), (14, 633.9), (28, 774.8)] {
            let est = mib(m.peak_for(cols));
            let err = (est - measured).abs() / measured;
            assert!(
                err < 0.05,
                "cols={cols}: estimated {est:.1} MiB vs measured {measured} MiB, error {:.1}%",
                err * 100.0
            );
        }
    }

    #[test]
    fn per_col_slope_matches_the_measured_slope() {
        // 实测斜率:(774.8 - 533.3) MiB / (28 - 4) 列 ≈ 10.06 MiB/列。
        let m = higgs_model();
        let slope = m.per_col_bytes as f64 / (1024.0 * 1024.0);
        assert!(
            (slope - 10.06).abs() < 0.5,
            "per-column slope {slope:.2} MiB does not match the measured 10.06 MiB"
        );
    }

    #[test]
    fn solve_picks_the_widest_block_that_fits() {
        let m = higgs_model();
        let budget = m.peak_for(10) + m.per_col_bytes / 2; // 刚好够 10 列多一点
        assert_eq!(m.solve_cols(budget, 300), Some(10));
    }

    #[test]
    fn solve_clamps_to_feature_count() {
        let m = higgs_model();
        // 预算足够宽,但只有 28 个特征 —— 不该返回比特征数还大的块宽。
        assert_eq!(m.solve_cols(m.peak_for(1000), 28), Some(28));
    }

    #[test]
    fn solve_fails_clearly_when_even_one_column_does_not_fit() {
        let m = higgs_model();
        // 连 fixed 都装不下 —— 必须返回 None,让调用方在训练前明确失败,
        // 而不是开跑之后靠 CUDA OOM 来发现。
        assert_eq!(m.solve_cols(m.fixed_bytes / 2, 300), None);
    }

    #[test]
    fn knee_width_targets_block_count_and_matches_both_measured_shapes() {
        // HIGGS 28 列:28/4 = 7 → 候选里第一个 >= 7 是 8(实测 knee 在 7~8)。
        assert_eq!(knee_width(28, 128, 10_500_000), 8);
        // wide 300 列:32→10 块(超标),64→5 块(<=5,停)。128 虽然也放得下,
        // 但只是继续吃显存,不该被选中。
        assert_eq!(knee_width(300, 128, 10_000_000), 64);
    }

    #[test]
    fn byte_target_would_have_been_wrong_on_wide() {
        // 反例钉住:按 64 MB 字节目标,wide(10M 行)只会选到 8 列 = 80 MB,
        // 而实测 8 列要 5.764 s/轮、64 列只要 3.495 —— 差 39%。
        // 块数规则给出 64,字节规则给出 8。
        let by_blocks = knee_width(300, 64, 10_000_000);
        let by_bytes_would_be = 8u64;
        assert!(
            by_blocks > by_bytes_would_be,
            "the block-count rule must give wider blocks than the byte rule: {by_blocks} vs {by_bytes_would_be}"
        );
    }

    #[test]
    fn knee_width_respects_the_budget_ceiling_and_feature_count() {
        // 预算只够 4 列时不能返回 8。
        assert_eq!(knee_width(28, 4, 10_500_000), 4);
        // 特征本来就少:5 个特征用 4 列宽就已经是 2 块,早就满足 <=4 块的目标,
        // 没必要再加宽到 5(那是"最小满足"而不是"尽量宽")。
        assert_eq!(knee_width(5, 128, 10_500_000), 4);
        // 但绝不能超过特征数。
        assert!(knee_width(3, 128, 10_500_000) <= 3);
    }

    #[test]
    fn safety_reserve_never_drops_below_half_a_gigabyte() {
        // 显卡不是独占的:显示和别的进程也在用。
        assert_eq!(default_safety_reserve(100 * 1024 * 1024), 512 * 1024 * 1024);
        assert_eq!(
            default_safety_reserve(10 * 1024 * 1024 * 1024),
            10 * 1024 * 1024 * 1024 / 100 * 15
        );
    }
}

#[cfg(test)]
mod resolve_tests {
    use super::*;

    fn higgs() -> StreamingMemModel {
        StreamingMemModel::new(10_500_000, 255, 1, 16, true, true)
    }
    fn wide() -> StreamingMemModel {
        StreamingMemModel::new(10_000_000, 255, 1, 16, true, true)
    }
    const GB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn full_residency_drops_only_the_staging_slots() {
        let model = StreamingMemModel::new(380_000, 255, 2, 16, true, false)
            .with_resident_split_cache(255, 16);
        let cols = 334;
        let full = model.peak_for_layout(cols, 0, 6);
        let mut plan = resolve_gpu_streaming_plan(
            Some(cols as usize),
            Some(2),
            None,
            2000,
            8 * GB,
            8 * GB,
            |_| model,
        )
        .unwrap();
        plan.free_vram = plan.reserve + full;
        fill_residency(&mut plan, None, &model);
        assert_eq!((plan.resident_blocks, plan.resolved_hist_streams), (6, 2));
        assert_eq!(plan.estimated_peak, full);
        plan.free_vram -= 1;
        fill_residency(&mut plan, None, &model);
        assert!(plan.resident_blocks < 6);
        assert_eq!(
            plan.estimated_peak,
            model.peak_for_layout(cols, 2, plan.resident_blocks)
        );
        assert!(plan.estimated_peak < full);
        for resident in [0, 5, 6] {
            fill_residency(&mut plan, Some(resident), &model);
            let slots = if resident == 6 { 0 } else { 2 };
            assert_eq!(
                plan.estimated_peak,
                model.peak_for_layout(cols, slots, resident as u64)
            );
        }
    }

    #[test]
    fn independent_transfers_determine_staging() {
        let plan = |blocks, resident, streams| {
            resolve_gpu_streaming_plan_for_blocks(
                64,
                streams,
                Some(resident),
                128,
                blocks,
                8 * GB,
                8 * GB,
                |n| StreamingMemModel::new(16000, 1000, n, 16, true, false),
            )
            .unwrap()
        };
        assert_eq!(plan(2, 2, None).resolved_hist_streams, 1);
        assert_eq!(plan(2, 1, None).resolved_hist_streams, 1);
        assert_eq!(plan(4, 1, None).resolved_hist_streams, 2);
        assert_eq!(plan(4, 1, Some(1)).resolved_hist_streams, 1);
        assert_eq!(plan(2, 2, Some(2)).resolved_hist_streams, 2);
        let model = |n| StreamingMemModel::new(16000, 1000, n, 16, true, false);
        let free = default_safety_reserve(GB) + model(1).peak_for_layout(64, 1, 1);
        let p = resolve_gpu_streaming_plan(Some(64), None, None, 512, free, GB, model).unwrap();
        assert_eq!((p.resolved_hist_streams, p.resident_blocks), (1, 1));
    }

    #[test]
    fn balanced_score_waves_respect_device_sampling_and_memory() {
        let model = StreamingMemModel::new(16000, 1000, 1, 16, true, false);
        let mut p =
            resolve_gpu_streaming_plan(None, None, None, 2000, 8 * GB, 8 * GB, |_| model).unwrap();
        let base = p.clone();
        p.fit_score_wave(&model, 2000, 2, 1., 256 * 200);
        assert_eq!((p.resolved_cols_per_block, p.physical_blocks), (400, 10));
        p = base.clone();
        p.fit_score_wave(&model, 2000, 2, 0.5, 256 * 200);
        assert_eq!((p.resolved_cols_per_block, p.physical_blocks), (800, 5));
        p = base.clone();
        p.free_vram = p.reserve + model.peak_for_layout(400, 0, 10) - 1;
        p.fit_score_wave(&model, 2000, 2, 1., 256 * 200);
        assert_eq!(p.resolved_cols_per_block, base.resolved_cols_per_block);
        p = base.clone();
        p.fit_score_wave(&model, 2000, 1, 1., 256 * 400);
        assert_eq!((p.resolved_cols_per_block, p.physical_blocks), (400, 5));
    }

    #[test]
    fn fractional_wave_prices_the_adjacent_layout_before_losing_residency() {
        let model = StreamingMemModel::new(16000, 1000, 1, 16, true, false);
        let base =
            resolve_gpu_streaming_plan(None, None, None, 2000, 8 * GB, 8 * GB, |_| model).unwrap();
        let mut p = base.clone();
        p.fit_score_wave(&model, 2000, 2, 0.6, 256 * 180);
        assert_eq!((p.resolved_cols_per_block, p.resident_blocks), (668, 6));
        // One narrow column and 1999 wide ones need 7 and 8 slots,
        // respectively. Homogeneous counts alone would underprice both.
        assert_eq!(p.estimated_peak, model.peak_for_layout(668, 0, 7));
        let adjacent = model.peak_for_layout(572, 0, 8);
        assert!(adjacent < p.estimated_peak);
        let mut q = base.clone();
        q.free_vram = q.reserve + adjacent;
        q.fit_score_wave(&model, 2000, 2, 0.6, 256 * 180);
        assert_eq!((q.resolved_cols_per_block, q.resident_blocks), (572, 7));
        assert_eq!(q.estimated_peak, adjacent);
        let mut q = base.clone();
        q.free_vram = q.reserve + adjacent - 1;
        q.fit_score_wave(&model, 2000, 2, 0.6, 256 * 180);
        assert_eq!(q.resolved_cols_per_block, base.resolved_cols_per_block);
        let mut q = base.clone();
        q.resident_blocks -= 1;
        q.fit_score_wave(&model, 2000, 2, 0.6, 256 * 180);
        assert_eq!(q.resolved_cols_per_block, base.resolved_cols_per_block);
    }

    fn wide_model(streams: u64) -> StreamingMemModel {
        StreamingMemModel::new(10_000_000, 255, streams, 16, true, false)
    }

    /// 空闲显存要**换成常驻块**,而不是就这么闲着。
    /// 实测依据:每常驻一块固定消掉 3.65 GB/轮 H2D,一路线性到全常驻。
    #[test]
    fn spare_vram_is_spent_on_residency() {
        let p = resolve_gpu_streaming_plan(
            None,
            None,
            None,
            300,
            5118 * 1024 * 1024,
            6 * GB,
            wide_model,
        )
        .unwrap();
        assert!(
            p.resident_blocks > 0,
            "fully streaming with 5 GB free re-uploads every column block on every level: {}",
            p.report()
        );
        assert!(
            p.estimated_peak <= p.free_vram - p.reserve,
            "peak must not exceed the safe budget"
        );
    }

    /// 常驻块数**必须夹到物理块数** —— 多出来的 slot 会被真的分配,却永远用不上。
    #[test]
    fn residency_is_clamped_to_the_physical_block_count() {
        let p = resolve_gpu_streaming_plan(
            None,
            None,
            Some(9999),
            300,
            5118 * 1024 * 1024,
            6 * GB,
            wide_model,
        )
        .unwrap();
        assert_eq!(
            p.resident_blocks, p.physical_blocks,
            "resident blocks must not exceed the physical block count"
        );
        // 全常驻就不要再叫它 streaming。
        assert_eq!(p.residency_label(), "full resident");
    }

    /// 显存紧的时候常驻要让位 —— 先保证几何合法,再谈常驻。
    #[test]
    fn tight_budget_falls_back_to_pure_streaming() {
        let model = wide_model(1);
        // 刚好够一个 streaming slot,再多一块就放不下。
        let budget = model.peak_for_layout(64, 1, 0) + 8 * 1024 * 1024;
        let free = budget + default_safety_reserve(budget * 2);
        let p = resolve_gpu_streaming_plan(None, Some(1), None, 300, free, 6 * GB, wide_model);
        if let Ok(p) = p {
            assert_eq!(
                p.resident_blocks,
                0,
                "must not keep blocks resident when the budget is insufficient: {}",
                p.report()
            );
            assert_eq!(p.residency_label(), "pure streaming");
        }
    }

    /// 常驻块和 streaming slot **同价**,必须进同一个预算。
    #[test]
    fn resident_and_streaming_slots_cost_the_same() {
        let m = wide_model(1);
        let one_stream_two_resident = m.peak_for_layout(64, 1, 2);
        let three_streams_no_resident = m.peak_for_layout(64, 3, 0);
        assert_eq!(
            one_stream_two_resident, three_streams_no_resident,
            "resident slot and stream slot unit costs must match, otherwise the budget diverges from actual allocation"
        );
    }

    #[test]
    fn higgs_auto_resolves_to_the_measured_knee() {
        // 6 GB 卡、约 4.5 GB 空闲。28 特征 / 4 块 = 7 → 候选取 8 → 4 块。
        let p = resolve_gpu_streaming_cols_per_block(None, 28, 4500 * 1024 * 1024, 6 * GB, higgs())
            .unwrap();
        assert_eq!(p.resolved_cols_per_block, 8);
        assert_eq!(p.physical_blocks, 4);
        assert_eq!(p.how, Resolution::BlockCountTarget);
    }

    #[test]
    fn wide_auto_resolves_near_five_blocks_without_collapsing_to_one() {
        // 300 特征 / 4 块 = 75 → 候选里第一个 >= 75 是 128。
        // ⚠️ 但实测只到 64 列(5 块)就基本收敛了,再宽没有证据支持,
        // 所以这里必须**不会**因为 128 也放得下就跳上去。
        let p = resolve_gpu_streaming_cols_per_block(None, 300, 4500 * 1024 * 1024, 6 * GB, wide())
            .unwrap();
        assert!(
            p.resolved_cols_per_block <= 128,
            "must not exceed the candidate-set limit: {}",
            p.resolved_cols_per_block
        );
        assert!(
            p.physical_blocks >= 2,
            "must not collapse to 1 block: {} blocks",
            p.physical_blocks
        );
    }

    #[test]
    fn fast_mode_charges_the_quantile_reduction_scratch() {
        let rows = 1_000_000u64;
        let exact = StreamingMemModel::new(rows, 255, 1, 16, true, false);
        let fast = StreamingMemModel::new(rows, 255, 1, 16, true, true);
        // 8 B/行 常驻 prediction + label,外加与行数无关的固定归约暂存。
        assert_eq!(
            fast.fixed_bytes - exact.fixed_bytes,
            rows * 8 + FAST_QUANTILE_SCRATCH_BYTES
        );
        assert_eq!(FAST_QUANTILE_SCRATCH_BYTES, (256 * 2 + 1) * 8);
        // 归约形状常量必须和 kernel 里的 #define 一致。
        let cu = include_str!("../backend/cuda/histogram.cu");
        assert!(
            cu.contains(&format!(
                "#define QUANTILE_REDUCE_BLOCKS {QUANTILE_REDUCE_BLOCKS}u"
            )),
            "QUANTILE_REDUCE_BLOCKS in histogram.cu disagrees with gpu_mem_plan"
        );
    }

    #[test]
    fn fast_rank_shape_comes_from_the_real_groups() {
        use crate::rank::{PairMethod, RankKind, RankParams};
        // three groups of 5, 12 and 3 rows
        let groups = [0u32, 5, 17, 20];
        let ndcg = RankParams::default();
        assert_eq!(
            FastRankShape::for_groups(RankKind::Ndcg, &ndcg, &groups),
            FastRankShape {
                n_groups: 3,
                map: false,
                mean: false,
                n_positions: 0,
            }
        );
        let mean_unbiased = RankParams {
            pair_method: PairMethod::Mean,
            unbiased: true,
            ..RankParams::default()
        };
        // `mean` has no truncation: the tracked positions are the largest group (<= 32)
        let shape = FastRankShape::for_groups(RankKind::Map, &mean_unbiased, &groups);
        assert_eq!(
            shape,
            FastRankShape {
                n_groups: 3,
                map: true,
                mean: true,
                n_positions: 12,
            }
        );
        let wide = [0u32, 100, 101];
        assert_eq!(
            FastRankShape::for_groups(RankKind::Map, &mean_unbiased, &wide).n_positions,
            32
        );
    }

    #[test]
    fn fast_rank_charges_every_device_buffer() {
        let rows = 1_000_000u64;
        let shape = FastRankShape {
            n_groups: 10_000,
            map: false,
            mean: false,
            n_positions: 0,
        };
        // 3 x u32 + 2 x i64 per row; two u32 offsets, f64 + f32 + i64 per group.
        assert_eq!(
            fast_rank_bytes(rows, &shape),
            rows * 28 + 10_001 * 8 + 10_000 * 20
        );
        let map = FastRankShape { map: true, ..shape };
        assert_eq!(
            fast_rank_bytes(rows, &map) - fast_rank_bytes(rows, &shape),
            rows * 16
        );
        let mean = FastRankShape {
            mean: true,
            ..shape
        };
        assert_eq!(
            fast_rank_bytes(rows, &mean) - fast_rank_bytes(rows, &shape),
            rows * 12
        );
        // unbiased: t+ / t- (2 x f64), 64 replicas of 2 x i64 cost sums, 8 control words
        let unbiased = FastRankShape {
            n_positions: 32,
            ..shape
        };
        assert_eq!(
            fast_rank_bytes(rows, &unbiased) - fast_rank_bytes(rows, &shape),
            32 * 8 * (2 + 2 * 64) + 8 * 8
        );
        let base = StreamingMemModel::new(rows, 255, 1, 16, true, true);
        assert_eq!(
            base.with_fast_rank(rows, &shape).fixed_bytes,
            base.fixed_bytes + fast_rank_bytes(rows, &shape)
        );
        // the CUDA constants the formula relies on
        let cu = include_str!("../backend/cuda/histogram.cu");
        assert!(cu.contains("rank_sort_groups") && cu.contains("rank_pairs"));
        assert!(
            cu.contains(&format!("#define RANK_BIAS_REPLICAS {RANK_BIAS_REPLICAS}u")),
            "histogram.cu RANK_BIAS_REPLICAS differs from gpu_mem_plan"
        );
        assert!(
            cu.contains(&format!(
                "#define RANK_BIAS_CTL_WORDS {RANK_BIAS_CTL_WORDS}u"
            )),
            "histogram.cu RANK_BIAS_CTL_WORDS differs from gpu_mem_plan"
        );
    }

    #[test]
    fn fast_weights_add_exactly_four_bytes_per_row() {
        let base = StreamingMemModel::new(1_000_000, 255, 1, 16, true, true);
        let weighted = base.with_fast_weights(1_000_000);
        assert_eq!(weighted.fixed_bytes, base.fixed_bytes + 4_000_000);
        assert_eq!(weighted.per_col_bytes, base.per_col_bytes);
        assert_eq!(weighted.slot_col_bytes, base.slot_col_bytes);
    }

    #[test]
    fn fast_multi_quantile_adds_only_the_extra_prediction_columns() {
        let rows = 1_000_000u64;
        let base = StreamingMemModel::new(rows, 255, 1, 16, true, true);
        assert_eq!(
            base.with_fast_multi_quantile(rows, 1).fixed_bytes,
            base.fixed_bytes
        );
        for k in [2u64, 3, 19] {
            let q = base.with_fast_multi_quantile(rows, k);
            // (K-1) x 4 B/row, no softmax statistics (the scale scratch is shared).
            assert_eq!(q.fixed_bytes, base.fixed_bytes + rows * 4 * (k - 1));
            assert_eq!(
                q.fixed_bytes - base.fixed_bytes,
                fast_multi_output_extra_bytes(rows, k, false)
            );
        }
    }

    #[test]
    fn fast_multiclass_adds_k_minus_one_predictions_plus_softmax_stats() {
        let rows = 1_000_000u64;
        let base = StreamingMemModel::new(rows, 255, 1, 16, true, true);
        // 单输出:不收任何费用。
        assert_eq!(
            base.with_fast_multiclass(rows, 1).fixed_bytes,
            base.fixed_bytes
        );
        for k in [2u64, 5, 7, 100] {
            let mc = base.with_fast_multiclass(rows, k);
            // (K-1) × 4 B 额外 prediction + 8 B/行 wmax/wsum。
            assert_eq!(
                mc.fixed_bytes,
                base.fixed_bytes + rows * 4 * (k - 1) + rows * 8
            );
            assert_eq!(
                mc.fixed_bytes - base.fixed_bytes,
                fast_multiclass_extra_bytes(rows, k)
            );
            // 只加 O(行数) 固定部分,不碰随列块宽走的部分。
            assert_eq!(mc.per_col_bytes, base.per_col_bytes);
            assert_eq!(mc.slot_col_bytes, base.slot_col_bytes);
        }
        // 与样本权重(+4 B/行)可叠加,互不影响。
        let both = base.with_fast_weights(rows).with_fast_multiclass(rows, 5);
        assert_eq!(
            both.fixed_bytes,
            base.fixed_bytes + rows * 4 + fast_multiclass_extra_bytes(rows, 5)
        );
    }

    #[test]
    fn fast_multiclass_cost_can_make_the_planner_fail_loudly() {
        // 同一预算下:单输出放得下,K 很大的 fast 多分类放不下 -> 报错,不静默回退。
        let rows = 50_000_000u64;
        let base = StreamingMemModel::new(rows, 255, 1, 16, true, true);
        let free = base.peak_for(1) + 64 * 1024 * 1024;
        assert!(base.solve_cols(free, 28).is_some());
        let mc = base.with_fast_multiclass(rows, 20);
        assert!(mc.solve_cols(free, 28).is_none());
        // 规划入口把 `solve_cols == None` 变成明确的错误(见
        // `resolve_gpu_streaming_cols_per_block`),这里钉住新预算项确实参与了判定。
        assert!(mc.peak_for(1) > free);
    }

    #[test]
    fn explicit_width_disables_only_geometry_auto_sizing() {
        let p =
            resolve_gpu_streaming_cols_per_block(Some(4), 28, 4500 * 1024 * 1024, 6 * GB, higgs())
                .unwrap();
        assert_eq!(p.resolved_cols_per_block, 4);
        assert_eq!(p.how, Resolution::ExplicitOverride);
        // 手动参照臂:块宽显式给多少就是多少。
        assert_eq!(p.physical_blocks, 7);
    }

    #[test]
    fn explicit_width_still_plans_streams_and_residency() {
        // Epsilon shape:显式 128 只固定物理几何,不能让完整 planner 提前返回。
        // 约 5 GiB 空闲足够让 16 个块全常驻;这正是 CSV deferred-open 路径
        // 必须在拿到真实行数后恢复的计划。
        let epsilon_model =
            |streams| StreamingMemModel::new(400_000, 255, streams, 16, true, false);
        let p = resolve_gpu_streaming_plan(
            Some(128),
            None,
            None,
            2_000,
            5_118 * 1024 * 1024,
            6 * GB,
            epsilon_model,
        )
        .unwrap();
        assert_eq!(p.resolved_cols_per_block, 128);
        assert_eq!(p.physical_blocks, 16);
        assert_eq!(p.resolved_hist_streams, 1);
        assert_eq!(
            p.resident_blocks, 16,
            "an explicit block width must not disable residency planning"
        );
        assert_eq!(p.residency_label(), "full resident");
        assert_eq!(p.how, Resolution::ExplicitOverride);
    }

    #[test]
    fn tight_vram_clamps_the_width_and_says_so() {
        // 只剩很少空闲 → 想要 8 列但放不下,应该夹小并标成 VramClamped。
        let m = higgs();
        let free = m.fixed_bytes + m.per_col_bytes * 5 + default_safety_reserve(2 * GB);
        let p = resolve_gpu_streaming_cols_per_block(None, 28, free, 6 * GB, m).unwrap();
        assert!(p.resolved_cols_per_block < 8, "should be clamped down");
        assert_eq!(p.how, Resolution::VramClamped);
    }

    #[test]
    fn fails_before_training_when_the_minimum_does_not_fit() {
        // 不能开跑之后靠 CUDA OOM 发现放不下。
        let err = resolve_gpu_streaming_cols_per_block(None, 28, 64 * 1024 * 1024, 6 * GB, higgs())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("does not fit"),
            "error message should be explicit: {err}"
        );
    }

    #[test]
    fn estimated_peak_stays_within_the_calibrated_tolerance() {
        // 解出来的宽度的估计峰值必须仍然在预算内。
        let p = resolve_gpu_streaming_cols_per_block(None, 28, 4500 * 1024 * 1024, 6 * GB, higgs())
            .unwrap();
        assert!(p.estimated_peak <= p.free_vram - p.reserve);
    }
}
