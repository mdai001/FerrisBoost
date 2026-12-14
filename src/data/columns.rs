//! 列块 —— 整个设计的核心数据结构。
//!
//! 关键约束:bin 数据存成扁平的 `Vec<u8>`,不是 `Vec<Vec<_>>`,也不带
//! 生命周期的 view 类型。取指针就能直接传给 C++,阶段 3 不用重构。

use crate::bins::{BinCode, BinData, BinSlice, BinWidth};
use crate::types::{FeatId, GradPairFixed};

/// 一组特征的量化数据,列主序存放。
///
/// 内存布局:`data[local_feat * n_rows + row]`
///
/// 列主序是刻意的 —— 直方图累加时按特征遍历,这样访存是连续的。
/// 行主序(XGBoost 的 Ellpack)在这个访问模式下每次都跨 stride。
#[derive(Clone)]
pub struct ColumnBlock {
    /// 本块包含的全局特征 id,升序。
    pub feat_ids: Vec<FeatId>,
    /// 扁平的 bin 数据,长度 = feat_ids.len() * n_rows。
    ///
    /// The element width is the block's: 8 bits unless its features need more
    /// bins (see `crate::bins`). A block never mixes widths.
    pub data: BinData,
    pub n_rows: usize,
}

impl ColumnBlock {
    pub fn n_feats(&self) -> usize {
        self.feat_ids.len()
    }

    /// 取某个局部特征的整列。
    pub fn column(&self, local_feat: usize) -> BinSlice<'_> {
        let start = local_feat * self.n_rows;
        self.data.as_slice().slice(start..start + self.n_rows)
    }

    /// Storage width of every column in this block.
    pub fn width(&self) -> BinWidth {
        self.data.width()
    }

    /// The whole payload, borrowed at its width.
    pub fn bins(&self) -> BinSlice<'_> {
        self.data.as_slice()
    }
}

/// 分箱边界。所有列块共享,常驻内存。
///
/// `cuts[feat]` 是该特征的切分点,长度 = 该特征实际 bin 数 - 1。
/// 不同特征的 bin 数可以不同(低基数特征用不满 max_bin)。
#[derive(Clone)]
pub struct BinCuts {
    /// 扁平存放,用 offsets 索引。
    pub values: Vec<f32>,
    /// `offsets[feat]..offsets[feat+1]` 是该特征的切分点范围。
    pub offsets: Vec<u32>,
    /// hist_offsets[feat] = 前面所有特征的 bin 数之和。
    /// 预计算的前缀和,直方图索引每次都要用,不能现算。
    hist_offsets: Vec<u32>,
    /// Per-feature categorical flag; empty = every feature is numeric.
    ///
    /// A categorical feature's cuts are `[1, 2, .., max_code]`, so its bin is
    /// the category code (`n_bins = max_code + 1`, absent codes included, as
    /// in XGBoost). Quantization goes through `find_bin`, which maps unseen
    /// codes to a bin that is in no category set.
    categorical: Vec<bool>,
    /// Category names of the categorical features whose input named them
    /// (string dictionaries): code `i` of feature `f` is the `i`-th entry.
    /// Readers of named input re-code by value with this table, and training
    /// stores it in the model. `None` for numeric / integer-coded data.
    categories: Option<std::sync::Arc<crate::category_names::CategoryTable>>,
}

impl BinCuts {
    pub fn new(values: Vec<f32>, offsets: Vec<u32>) -> Self {
        assert!(
            !offsets.is_empty(),
            "cuts offsets must contain at least the leading 0"
        );
        assert_eq!(offsets[0], 0, "cuts offsets must start at 0");
        assert_eq!(
            offsets.last().copied().map(|v| v as usize),
            Some(values.len()),
            "the last cuts offset must equal the values length"
        );
        assert!(
            offsets.windows(2).all(|w| w[0] <= w[1]),
            "cuts offsets must be non-decreasing"
        );
        assert!(
            values.iter().all(|v| v.is_finite()),
            "cuts must all be finite"
        );
        let n_feats = offsets.len().saturating_sub(1);
        let mut hist_offsets = Vec::with_capacity(n_feats + 1);
        let mut acc = 0u32;
        hist_offsets.push(0);
        for f in 0..n_feats {
            // 该特征的 bin 数 = 切分点数 + 1
            let n_cuts = offsets[f + 1] - offsets[f];
            let cuts = &values[offsets[f] as usize..offsets[f + 1] as usize];
            assert!(
                cuts.windows(2).all(|w| w[0] < w[1]),
                "cuts must be strictly increasing within each feature"
            );
            acc = acc
                .checked_add(n_cuts + 1)
                .expect("total histogram bin count exceeds u32");
            hist_offsets.push(acc);
        }
        Self {
            values,
            offsets,
            hist_offsets,
            categorical: Vec::new(),
            categories: None,
        }
    }

    /// Attach the category names of named categorical features.
    pub fn with_categories(
        mut self,
        categories: Option<std::sync::Arc<crate::category_names::CategoryTable>>,
    ) -> Self {
        self.categories = categories;
        self
    }

    /// Category names of named categorical features (see the field docs).
    pub fn categories(&self) -> Option<&std::sync::Arc<crate::category_names::CategoryTable>> {
        self.categories.as_ref()
    }

    /// Cuts of a categorical feature whose largest code is `max_code`:
    /// `[1, 2, .., max_code]`, i.e. `max_code + 1` bins, one per code.
    pub fn categorical_cuts(max_code: u32) -> Vec<f32> {
        (1..=max_code).map(|c| c as f32).collect()
    }

    /// Mark features as categorical. Every flagged feature's cuts must be the
    /// consecutive codes `[1, .., max_code]` (see [`Self::categorical_cuts`]).
    /// An all-false list leaves the cuts untouched.
    pub fn with_categorical(mut self, flags: &[bool]) -> anyhow::Result<Self> {
        if !flags.iter().any(|&f| f) {
            return Ok(self);
        }
        crate::ensure_input!(
            flags.len() == self.n_feats(),
            "categorical flags cover {} features, cuts have {}",
            flags.len(),
            self.n_feats()
        );
        for (f, _) in flags.iter().enumerate().filter(|(_, &c)| c) {
            let cuts = self.cuts_for(f as FeatId);
            crate::ensure_input!(
                cuts.len() <= crate::categorical::MAX_CAT_CODE_WIDE as usize
                    && cuts.iter().enumerate().all(|(i, &c)| c == (i + 1) as f32),
                "categorical feature {f} needs consecutive code cuts [1..max_code] with \
                 max_code <= {} (at most {} categories)",
                crate::categorical::MAX_CAT_CODE_WIDE,
                crate::categorical::MAX_CAT_CODE_WIDE + 1
            );
        }
        self.categorical = flags.to_vec();
        Ok(self)
    }

    /// Whether this feature is categorical.
    pub fn is_categorical(&self, feat: FeatId) -> bool {
        self.categorical
            .get(feat as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Whether any feature is categorical.
    pub fn has_categorical(&self) -> bool {
        self.categorical.iter().any(|&c| c)
    }

    /// Per-feature categorical flags (empty when all features are numeric).
    pub fn categorical_flags(&self) -> &[bool] {
        &self.categorical
    }

    /// 直方图的总长度(所有特征的 bin 数之和)。
    pub fn total_bins(&self) -> usize {
        *self.hist_offsets.last().unwrap_or(&0) as usize
    }

    pub fn n_feats(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn cuts_for(&self, feat: FeatId) -> &[f32] {
        let f = feat as usize;
        let (a, b) = (self.offsets[f] as usize, self.offsets[f + 1] as usize);
        &self.values[a..b]
    }

    /// 该特征的 bin 数(切分点数 + 1)。
    pub fn n_bins(&self, feat: FeatId) -> usize {
        self.cuts_for(feat).len() + 1
    }

    /// Storage width of this feature's bins: 8 bits unless it has more bins
    /// than an 8-bit code can hold next to its sentinels.
    ///
    /// Panics if no supported width holds the feature; constructors of cuts
    /// that feed training validate this first ([`Self::check_widths`]).
    pub fn bin_width(&self, feat: FeatId) -> BinWidth {
        BinWidth::for_feature(self.n_bins(feat), self.is_categorical(feat))
            .expect("feature has more bins than the widest bin storage; validate with check_widths")
    }

    /// Per-feature storage widths.
    pub fn widths(&self) -> Vec<BinWidth> {
        (0..self.n_feats() as FeatId)
            .map(|f| self.bin_width(f))
            .collect()
    }

    /// Whether any feature needs bins wider than 8 bits.
    pub fn has_wide(&self) -> bool {
        (0..self.n_feats() as FeatId).any(|f| {
            BinWidth::for_feature(self.n_bins(f), self.is_categorical(f)) != Some(BinWidth::U8)
        })
    }

    /// Every feature fits a supported bin width.
    pub fn check_widths(&self) -> anyhow::Result<()> {
        for f in 0..self.n_feats() as FeatId {
            crate::ensure_input!(
                BinWidth::for_feature(self.n_bins(f), self.is_categorical(f)).is_some(),
                "feature {f} has {} bins; at most {} are supported",
                self.n_bins(f),
                crate::bins::MAX_BIN_LIMIT_WIDE
            );
        }
        Ok(())
    }

    /// The width of a block holding `feat_ids` (all of one width by
    /// construction, see [`partition_features_by_width`]).
    pub fn block_width(&self, feat_ids: &[FeatId]) -> BinWidth {
        let w = feat_ids
            .first()
            .map_or(BinWidth::U8, |&f| self.bin_width(f));
        debug_assert!(
            feat_ids.iter().all(|&f| self.bin_width(f) == w),
            "a column block must hold features of a single bin width"
        );
        w
    }

    /// 直方图里该特征的起始偏移。直方图按特征拼接存放。
    pub fn hist_offset(&self, feat: FeatId) -> usize {
        self.hist_offsets[feat as usize] as usize
    }

    /// 一个列块的直方图偏移表,块内局部编号。
    ///
    /// hist_offset() 是全局偏移,但块的直方图只覆盖自己那组特征,
    /// 所以要重新做一次前缀和。长度 = feat_ids.len() + 1,最后一项
    /// 就是这个块的直方图总长度。
    ///
    /// 这张表直接对应 FFI 签名里的 `const uint32_t* feat_offsets`。
    pub fn block_hist_offsets(&self, feat_ids: &[FeatId]) -> Vec<u32> {
        let mut offsets = Vec::with_capacity(feat_ids.len() + 1);
        let mut acc = 0u32;
        offsets.push(0);
        for &f in feat_ids {
            acc += self.n_bins(f) as u32;
            offsets.push(acc);
        }
        offsets
    }

    /// 从 XGBoost 的 `QuantileDMatrix.get_quantile_cut()` 转过来。
    ///
    /// **两边的表示不一样,别直接塞。** XGBoost 给的是 bin **边界**:
    /// 每个特征前面有一个 `-inf`,后面有一个比最大值还大的哨兵。
    /// 8 个唯一值的特征拿到的是 `[-inf, 1, 2, 3, 4, 5, 6, 7, 14]`,
    /// 9 个数 8 个 bin。我们的 `cuts` 只存中间那些内部边界
    /// (`[1..7]`,7 个切分点 8 个 bin),所以两头都要掐掉。
    ///
    /// 掐完剩下的必须严格递增且有限,不满足就是上游给错了,直接报错
    /// 而不是硬着头皮建一个语义错乱的 BinCuts。
    pub fn from_xgboost_edges(indptr: &[u32], edges: &[f32]) -> anyhow::Result<Self> {
        let n_feats = indptr.len().saturating_sub(1);
        let mut values = Vec::new();
        let mut offsets = Vec::with_capacity(n_feats + 1);
        offsets.push(0u32);

        for f in 0..n_feats {
            let (lo, hi) = (indptr[f] as usize, indptr[f + 1] as usize);
            let slice = edges
                .get(lo..hi)
                .ok_or_else(|| anyhow::anyhow!("feature {f} indptr {lo}..{hi} is out of range"))?;

            // 前面的 -inf 和最后的上界哨兵都不是我们的切分点
            let slice = match slice.split_first() {
                Some((first, rest)) if !first.is_finite() => rest,
                _ => slice,
            };
            let slice = slice.split_last().map_or(&[][..], |(_, rest)| rest);

            for (i, &v) in slice.iter().enumerate() {
                if !v.is_finite() {
                    anyhow::bail!("cut {i} of feature {f} is not finite: {v}");
                }
                if i > 0 && v <= slice[i - 1] {
                    anyhow::bail!(
                        "cuts of feature {f} are not strictly increasing: {} is followed by {v}",
                        slice[i - 1]
                    );
                }
            }
            values.extend_from_slice(slice);
            offsets.push(values.len() as u32);
        }
        Ok(Self::new(values, offsets))
    }

    /// 给一个值定 bin。语义必须和 sketch::cuts 一致:
    /// cut 是上界,落入第一个满足 `v < cuts[i]` 的 i。
    ///
    /// NaN(缺失)不走这里 —— 它在训练时由 default direction 决定
    /// 去向,不占 bin。调用方负责先判断。
    ///
    /// The result fits the feature's [`Self::bin_width`]; quantizers narrow it
    /// with `BinCode::from_bin`.
    pub fn find_bin(&self, feat: FeatId, value: f32) -> u32 {
        if self.is_categorical(feat) {
            return crate::categorical::code_to_bin(value, self.n_bins(feat));
        }
        let cuts = self.cuts_for(feat);
        cuts.partition_point(|&c| c <= value) as u32
    }
}

/// The stored bin of one non-missing-or-NaN value at width `B`: NaN (the only
/// missing representation once `missing=` sentinels are mapped) is the
/// width's missing sentinel, everything else goes through
/// [`BinCuts::find_bin`]. Every quantizer goes through this one function so the
/// widths cannot diverge.
#[inline(always)]
pub fn quantize_value<B: BinCode>(cuts: &BinCuts, feat: FeatId, value: f32) -> B {
    if value.is_nan() {
        B::MISSING
    } else {
        B::from_bin(cuts.find_bin(feat, value))
    }
}

/// 分箱边界从哪来。
///
/// `Provided` 不只是测试用的口子:
///
/// - 和 XGBoost 对拍时,注入它的 cuts 就能把「分箱差异」和「训练逻辑
///   差异」彻底分开 —— 两边分箱一样时预测必须逐位相同,不一样时才
///   允许分岔。
/// - 验证集必须复用训练集的 cuts(见 CLAUDE.md)。
/// - 将来跨机训练,各方必须用同一套 cuts,入口就是这里。
pub enum BinningStrategy<'a> {
    /// 自己建草图算(默认)
    Sketch { max_bins: usize },
    /// Like `Sketch`, with `categorical[f]` marking feature `f` as categorical:
    /// its values are integer codes `0..=65533` binned one per code (no sketch).
    /// A shorter (or empty) list leaves the remaining features numeric.
    SketchTyped {
        max_bins: usize,
        categorical: &'a [bool],
    },
    /// 用外部给定的切分点
    Provided(&'a BinCuts),
}

/// 列块的划分策略。
///
/// 注意:按列数平分不等于按计算量平分 —— 高基数特征的直方图更大、
/// 枚举更慢。第一版先按列数分,拿到 profile 后再考虑按 bin 数加权。
/// 自动选一个 `cols_per_block`,让**块数尽量对齐线程数**。
///
/// **为什么需要它**:列块是唯一的并行维度,所以块数决定并行度上限,
/// 而**块数不整除线程数就直接变成利用率损失** —— 实测 wide 300 列、
/// `cols_per_block=32` 是 10 个块跑 8 个线程,要两波,利用率只有 67%,
/// 正好等于理论值 10/(2×8)=62.5%。同一形状下 XGBoost 是 98%,
/// 而两边的**每单位 work 效率其实差不多**(CPU 膨胀 2.44× vs 2.62×),
/// 所以那一整段扩展性差距就是这个不对齐造成的。
/// 详见 CLAUDE 的「CPU probe:XGB 赢在利用率」。
///
/// 选法:从 `blocks = nthread` 开始,不够就往 `2×nthread`、`3×nthread` 试,
/// 直到每块的直方图放得进每个工作线程的缓存预算。**cache 约束优先于对齐** ——
/// 块太宽会让直方图掉出 L2,实测 300 列一块(1.2 MB)比 16 列一块(65 KB)
/// 连单线程都慢。
///
/// 返回值恒 ≥ 1。`nthread` 传**实际会用的线程数**(0 已经解析过)。
pub fn auto_cols_per_block(n_features: usize, nthread: usize, max_bin: usize) -> usize {
    // Leave equal space for the gradient tile and incoming bins. If the OS
    // exposes no data-cache geometry, retain the measured fallback.
    static L2: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let bytes = *L2.get_or_init(|| l2_bytes().unwrap_or(512 * 1024));
    cached_block_width(n_features, nthread, max_bin, bytes / 2)
}

fn l2_bytes() -> Option<usize> {
    let caches = std::fs::read_dir("/sys/devices/system/cpu/cpu0/cache").ok()?;
    caches.flatten().find_map(|entry| {
        let field = |name| std::fs::read_to_string(entry.path().join(name)).ok();
        if field("level")?.trim() != "2" || !matches!(field("type")?.trim(), "Data" | "Unified") {
            return None;
        }
        let value = field("size")?;
        let size = value.trim();
        let (digits, scale) = match size.as_bytes().last()? {
            b'K' => (&size[..size.len() - 1], 1024),
            b'M' => (&size[..size.len() - 1], 1024 * 1024),
            _ => (size, 1),
        };
        digits
            .parse::<usize>()
            .ok()?
            .checked_mul(scale)
            .filter(|&n| n > 0)
    })
}

fn cached_block_width(n_features: usize, nthread: usize, max_bin: usize, budget: usize) -> usize {
    let n = n_features.max(1);
    let workers = nthread.max(1).min(n);
    let bytes = max_bin
        .max(1)
        .saturating_add(1)
        .saturating_mul(std::mem::size_of::<GradPairFixed>());
    let per_worker = (budget / bytes).max(1);
    let waves = n.div_ceil(per_worker).div_ceil(workers);
    n.div_ceil(workers.saturating_mul(waves))
}

pub fn partition_features(n_feats: usize, cols_per_block: usize) -> Vec<Vec<FeatId>> {
    (0..n_feats as FeatId)
        .collect::<Vec<_>>()
        .chunks(cols_per_block)
        .map(|c| c.to_vec())
        .collect()
}

/// Column blocks that never mix bin widths.
///
/// Features of each width are chunked by `cols_per_block` in ascending order
/// (skipping the other width), and the blocks are ordered by their first
/// feature. With every feature at 8 bits this is exactly
/// [`partition_features`], so existing groupings, caches and plans are
/// unchanged; a wide feature only ever widens its own block.
///
/// Block order then no longer follows feature order everywhere, which is why
/// the cross-block split reduction breaks equal gains by feature id
/// (`split::reduce_best`), not by block position.
///
/// A 16-bit block holds `⌈cols_per_block / 2⌉` features, so its payload has
/// about the bytes of an 8-bit block: GPU slots are sized by the widest block
/// in bytes, and a wide block of full width would double every slot.
pub fn partition_features_by_width(widths: &[BinWidth], cols_per_block: usize) -> Vec<Vec<FeatId>> {
    assert!(cols_per_block > 0, "cols_per_block must be > 0");
    let mut classes: Vec<BinWidth> = widths.to_vec();
    classes.sort_unstable();
    classes.dedup();
    let mut blocks: Vec<Vec<FeatId>> = Vec::new();
    for w in classes {
        let feats: Vec<FeatId> = (0..widths.len() as FeatId)
            .filter(|&f| widths[f as usize] == w)
            .collect();
        let per_block = cols_per_block.div_ceil(w.bytes());
        blocks.extend(feats.chunks(per_block).map(|c| c.to_vec()));
    }
    blocks.sort_by_key(|b| b[0]);
    blocks
}

#[cfg(test)]
mod auto_block_tests {
    use super::cached_block_width;

    // Pin the legacy test profile independently of the host's L2.
    fn auto_cols_per_block(n: usize, workers: usize, bins: usize) -> usize {
        cached_block_width(n, workers, bins, 256 * 1024)
    }

    #[test]
    fn histogram_capacity_tracks_cache_and_bins() {
        assert_eq!(cached_block_width(1024, 2, 255, 128 * 1024), 32);
        assert_eq!(cached_block_width(1024, 2, 255, 512 * 1024), 128);
        assert_eq!(cached_block_width(1024, 2, 1023, 512 * 1024), 32);
        assert_eq!(cached_block_width(1024, 2, usize::MAX, 0), 1);
        assert!(super::auto_cols_per_block(1024, 2, 255) > 0);
    }

    /// 目标形状:300 列 / 8 线程应当落在 8 个块(每块 38 列),
    /// 这正是实测最快的那一档(487 ms vs 默认 32 列/10 块的 535 ms)。
    #[test]
    fn wide_data_aligns_block_count_to_thread_count() {
        let cols = auto_cols_per_block(300, 8, 255);
        assert_eq!(cols, 38);
        assert_eq!(
            300_usize.div_ceil(cols),
            8,
            "block count should equal the thread count"
        );
    }

    /// 线程少的时候对齐会让块变得太宽,直方图掉出 L2 —— 这时 cache 约束
    /// 必须压过对齐,退到 `k × nthread` 个块。
    #[test]
    fn cache_bound_wins_when_alignment_would_make_blocks_too_wide() {
        let cols = auto_cols_per_block(300, 1, 255);
        assert!(cols > 0, "column blocking must produce nonempty blocks");
        assert!(
            cols <= 64,
            "a 300-column block histogram is 1.2 MB and must not be chosen: {cols}"
        );
    }

    /// 窄数据:28 列 8 线程,应当切得足够细才能喂满线程。
    #[test]
    fn narrow_data_still_produces_at_least_thread_count_blocks() {
        let cols = auto_cols_per_block(28, 8, 255);
        assert!(
            cols <= 4,
            "28 columns on 8 threads should split to <=4 columns per block, got {cols}"
        );
        assert!(28_usize.div_ceil(cols) >= 7);
    }

    /// bin 数变小,cache 能放下更宽的块,对齐就更容易达成。
    #[test]
    fn smaller_max_bin_allows_wider_blocks() {
        assert!(auto_cols_per_block(300, 1, 32) >= auto_cols_per_block(300, 1, 255));
    }

    #[test]
    fn degenerate_inputs_never_return_zero() {
        for (f, t, b) in [(1, 1, 255), (1, 64, 255), (0, 0, 0), (7, 1000, 255)] {
            assert!(auto_cols_per_block(f, t, b) >= 1);
        }
    }
}

#[cfg(test)]
mod categorical_cut_tests {
    use super::BinCuts;

    #[test]
    fn categorical_cuts_above_the_code_limit_are_rejected() {
        // 254 codes stay 8-bit, one more stores the feature at 16 bits.
        let narrow = BinCuts::new((1..=253).map(|c| c as f32).collect(), vec![0, 253])
            .with_categorical(&[true])
            .unwrap();
        assert_eq!(narrow.bin_width(0), crate::bins::BinWidth::U8);
        let wide = BinCuts::new((1..=254).map(|c| c as f32).collect(), vec![0, 254])
            .with_categorical(&[true])
            .unwrap();
        assert_eq!(wide.bin_width(0), crate::bins::BinWidth::U16);
        let max = crate::categorical::MAX_CAT_CODE_WIDE as usize;
        let ok: Vec<f32> = (1..=max).map(|c| c as f32).collect();
        let ok_len = ok.len() as u32;
        assert!(BinCuts::new(ok, vec![0, ok_len])
            .with_categorical(&[true])
            .is_ok());
        // One more code would use the bin reserved for unseen categories.
        let over: Vec<f32> = (1..=max + 1).map(|c| c as f32).collect();
        let over_len = over.len() as u32;
        match BinCuts::new(over, vec![0, over_len]).with_categorical(&[true]) {
            Ok(_) => panic!("cuts past MAX_CAT_CODE_WIDE were accepted"),
            Err(err) => assert!(err.to_string().contains("at most"), "{err}"),
        }
    }
}

#[cfg(test)]
mod width_grouping_tests {
    use super::{partition_features, partition_features_by_width, BinCuts};
    use crate::bins::BinWidth::{U16, U8};

    #[test]
    fn all_narrow_grouping_is_the_contiguous_grouping() {
        for (n, cpb) in [(1, 1), (7, 3), (28, 4), (300, 38), (5, 64)] {
            assert_eq!(
                partition_features_by_width(&vec![U8; n], cpb),
                partition_features(n, cpb)
            );
        }
    }

    #[test]
    fn wide_features_get_their_own_blocks_in_first_feature_order() {
        let widths = [U8, U8, U16, U8, U16, U16, U8, U8];
        // 16-bit blocks hold ⌈cpb / 2⌉ features (about the bytes of an 8-bit block).
        let blocks = partition_features_by_width(&widths, 2);
        assert_eq!(
            blocks,
            vec![vec![0, 1], vec![2], vec![3, 6], vec![4], vec![5], vec![7]]
        );
        let blocks = partition_features_by_width(&widths, 4);
        assert_eq!(blocks, vec![vec![0, 1, 3, 6], vec![2, 4], vec![5], vec![7]]);
        for b in &blocks {
            assert!(b
                .iter()
                .all(|&f| widths[f as usize] == widths[b[0] as usize]));
        }
    }

    #[test]
    fn find_bin_does_not_wrap_above_255_bins() {
        let cuts: Vec<f32> = (1..600).map(|c| c as f32).collect();
        let n = cuts.len() as u32;
        let cuts = BinCuts::new(cuts, vec![0, n]);
        assert_eq!(cuts.n_bins(0), 600);
        assert_eq!(cuts.bin_width(0), U16);
        assert!(cuts.has_wide());
        assert_eq!(cuts.find_bin(0, 0.5), 0);
        assert_eq!(cuts.find_bin(0, 300.0), 300);
        assert_eq!(cuts.find_bin(0, 1e9), 599);
    }
}
