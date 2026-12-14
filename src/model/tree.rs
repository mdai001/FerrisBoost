//! 树结构和模型序列化。
//!
//! 输出格式对齐 XGBoost 的 JSON model schema —— 这是让这个项目从
//! 玩具变成工具的关键决定:训练用 ferrisboost,推理、SHAP、ONNX
//! 转换、现成流水线全部照旧能用。

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::de::Error as _;
use serde::{Deserialize, Serialize};

use crate::columns::BinCuts;
use crate::prediction_link::PredictionLink;
use crate::types::{FeatId, Objective};

/// 叶子的左右孩子下标。和 XGBoost 的编码一致。
const NO_CHILD: i32 = -1;

/// What XGBoost writes in `split_conditions` for a categorical node (the
/// smallest positive f32; the category set lives in `categories`).
const CATEGORICAL_SPLIT_COND: f32 = f32::from_bits(1);

/// XGBoost 用它表示根节点没有父亲(uint32 的 -1 落到 int32 上)。
const NO_PARENT: i32 = 2147483647;

/// Small models stay serial: constructing a private Rayon pool would cost more
/// than converting their compact tree arrays. An explicit worker override is
/// still honored so tests and callers can force either execution path.
const MODEL_TREE_PARALLEL_MIN_NODES: usize = 4096;
const MODEL_TREE_WORKER_MEMORY: usize = 1024 * 1024;

fn model_tree_conversion_workers(requested: usize, tree_count: usize, total_nodes: usize) -> usize {
    if tree_count <= 1 || (requested == 0 && total_nodes < MODEL_TREE_PARALLEL_MIN_NODES) {
        return 1;
    }
    crate::threading::bounded_io_workers(requested, tree_count, MODEL_TREE_WORKER_MEMORY)
}

fn model_tree_pool(workers: usize) -> Result<rayon::ThreadPool, serde_json::Error> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|e| {
            unsupported(format_args!(
                "model tree conversion thread pool failed: {e}"
            ))
        })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Node {
    pub feat: FeatId,
    pub split_cond: f32,
    pub left: i32,
    pub right: i32,
    /// 缺失值走左还是右。每个分裂独立学出来的,见 `split.rs`。
    pub default_left: bool,
    /// **已经乘过 learning_rate**。
    ///
    /// 收缩放在建树时做,不放在预测时 —— XGBoost 存下来的就是收缩后的
    /// 值,预测端不知道 eta 是多少。留到预测时再乘,导出的模型给
    /// XGBoost 加载就会整体偏大 eta 分之一倍。
    pub leaf_value: f32,
    pub is_leaf: bool,
    /// 分裂增益。只为导出服务:对应 XGBoost 的 `loss_changes`,
    /// 也就是 `get_score(importance_type="gain")` 的来源。
    pub gain: f32,
    /// 节点的二阶梯度和。同样只为导出服务:对应 `sum_hessian`,
    /// 也就是 importance 里的 "cover"。预测完全不看这两项。
    pub sum_hess: f32,
    /// Categorical split: the categories that go RIGHT, as little-endian 32-bit
    /// words (XGBoost's `CatBitField` layout; bit `c % 32` of word `c / 32`).
    /// Every other category goes left; NaN follows `default_left`. `None` for
    /// numeric splits and leaves, which compare `v < split_cond`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cats: Option<Box<[u32]>>,
}

impl Node {
    /// The branch decision of an internal node for a raw feature value:
    /// missing (NaN) follows `default_left`, a categorical node tests its
    /// right-going set, a numeric node compares `v < split_cond`.
    #[inline]
    pub fn goes_left(&self, v: f32) -> bool {
        if v.is_nan() {
            self.default_left
        } else if let Some(words) = &self.cats {
            crate::categorical::goes_left(words, v)
        } else {
            // XGBoost 的判据就是 v < split_cond 走左,不是 <=。
            v < self.split_cond
        }
    }

    pub fn leaf(value: f32, sum_hess: f32) -> Self {
        Self {
            feat: 0,
            split_cond: 0.0,
            left: NO_CHILD,
            right: NO_CHILD,
            default_left: false,
            leaf_value: value,
            is_leaf: true,
            gain: 0.0,
            sum_hess,
            cats: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Tree {
    pub nodes: Vec<Node>,
}

impl Tree {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// 加一个叶子,返回它的下标。根节点也走这条 —— 树从「一个叶子」
    /// 开始长,分裂时再就地改成内部节点。
    pub fn push_leaf(&mut self, value: f32, sum_hess: f32) -> usize {
        self.nodes.push(Node::leaf(value, sum_hess));
        self.nodes.len() - 1
    }

    /// 把一个叶子就地变成内部节点,并挂上两个新叶子。返回两个孩子的
    /// 下标。
    ///
    /// 孩子的下标一定大于父亲(只往数组尾部追加),`predict` 沿树
    /// 下降就不会绕圈 —— 这是个很便宜的不变量,别为了「原地复用被
    /// 删掉的节点」把它破坏掉。
    #[allow(clippy::too_many_arguments)]
    pub fn split_leaf(
        &mut self,
        node: usize,
        feat: FeatId,
        split_cond: f32,
        default_left: bool,
        gain: f32,
        left_value: f32,
        left_hess: f32,
        right_value: f32,
        right_hess: f32,
    ) -> (usize, usize) {
        debug_assert!(self.nodes[node].is_leaf, "only a leaf can be split");
        let left = self.push_leaf(left_value, left_hess);
        let right = self.push_leaf(right_value, right_hess);

        let n = &mut self.nodes[node];
        n.feat = feat;
        n.split_cond = split_cond;
        n.left = left as i32;
        n.right = right as i32;
        n.default_left = default_left;
        n.leaf_value = 0.0;
        n.is_leaf = false;
        n.gain = gain;

        (left, right)
    }

    /// Turn the split at `node` into a categorical split whose right-going
    /// category set is `cats` (see [`Node::cats`]). The numeric threshold is
    /// replaced by the placeholder XGBoost stores for categorical nodes.
    pub fn set_categories(&mut self, node: usize, cats: &crate::categorical::CatBits) {
        let n = &mut self.nodes[node];
        debug_assert!(
            !n.is_leaf,
            "a category set can only be set on an internal node"
        );
        n.cats = Some(cats.to_words().into_boxed_slice());
        n.split_cond = CATEGORICAL_SPLIT_COND;
    }

    /// Whether any split in this tree is categorical.
    pub fn has_categorical(&self) -> bool {
        self.nodes.iter().any(|n| n.cats.is_some())
    }

    /// 沿树下降,返回叶子值(已含 learning_rate)。
    ///
    /// 缺失用 NaN 表示,走 default 方向。**不能**直接写 `v < cond`
    /// 指望 NaN 自然落到右边:那样 default_left 就白学了,而且和
    /// XGBoost 的行为差一个方向。
    pub fn leaf_value(&self, features: &[f32]) -> f32 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let mut i = 0usize;
        loop {
            let n = &self.nodes[i];
            if n.is_leaf {
                return n.leaf_value;
            }
            let v = features[n.feat as usize];
            i = if n.goes_left(v) {
                n.left as usize
            } else {
                n.right as usize
            };
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub trees: Vec<Tree>,
    pub base_score: f32,
    pub objective: Objective,
    /// Stable training derivative-provider name. No executable code is saved.
    /// Prediction is self-contained; continuation requires the same provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_objective: Option<String>,
    /// Optional built-in output transform for a custom-objective model.
    /// Named links store only their stable identifier, never executable code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_link: Option<PredictionLink>,
    pub n_features: usize,
    /// 早停选中的轮次(0 起)。**预测默认不用它** —— XGBoost 3.4.1 的
    /// `Booster.predict()` 也是拿全部树算的,best_iteration 只是记在
    /// attributes 里的元信息。要截断到最佳轮次得显式调
    /// `predict_margin_upto`。
    ///
    /// (sklearn 那层包装的行为不一样,但我们对齐的是 Booster。)
    pub best_iteration: Option<usize>,
    /// 早停时最佳轮次的指标值,和 best_iteration 一起存进 attributes。
    pub best_score: Option<f32>,
    /// 训练时的**规范特征名与顺序**。空 = 位置模式(无表头 CSV / numpy)。
    ///
    /// 这是文件预测能按列名绑定的**唯一**依据:预测文件的列顺序可以和
    /// 训练时不同,Rust 按这份名单重排。空着就退回按位置绑定,并只能
    /// 校验列数。
    ///
    /// ⚠️ **标签列不在里面。** 标签是训练期的元信息,预测时不该被要求
    /// 提供 —— 把它混进特征名单会让「预测必须带标签列」这种错误契约
    /// 变得无法察觉。
    pub feature_names: Vec<String>,
    /// 绑定模式。`None` = **老模型**,没有记录过这件事。
    ///
    /// ⚠️ **空的 `feature_names` 有两种完全不同的来源**:numpy / 无表头 CSV
    /// 训出来的(真·位置模式),和本次改动之前从命名数据训出来的
    /// (其实是命名模式,只是没存名字)。两者在 JSON 里长得一模一样,
    /// 靠它们**猜不出**该怎么绑 —— 按位置绑一个本该按名字绑的模型,
    /// 遇到列序不同的预测文件就会静默算错。
    ///
    /// 所以这里显式记一笔:`None` 的模型做文件预测直接报错,让用户重训
    /// 或改用 numpy 预测,而不是替他赌一把。
    pub schema_mode: Option<SchemaMode>,
    /// 多分类每类的 base margin(长度 `num_class`);单输出模型为空,用
    /// `base_score`。第 i 棵树属于第 `i % num_class` 类(XGBoost
    /// `one_output_per_tree` 的 `tree_info`)。
    #[serde(default)]
    pub class_base_margins: Vec<f32>,
    /// 训练用的 `scale_pos_weight`,原样写进 `reg_loss_param`(XGBoost 保存
    /// 的是实际值)。只有 RegLossObj 家族(squarederror / logistic / gamma)
    /// 会写出来;老模型没有这个字段,默认 1。
    #[serde(default = "default_scale_pos_weight")]
    pub scale_pos_weight: f32,
    /// Per-feature categorical flag, serialized as XGBoost `feature_types`
    /// (`"c"` / `"q"`). Empty when every feature is numeric.
    #[serde(default)]
    pub feature_types: Vec<bool>,
    /// Position-bias estimates of an unbiased LambdaMART model
    /// (`lambdarank_unbiased`), stored in the objective JSON as `ti+` / `tj-`.
    #[serde(default)]
    pub rank_bias: Option<RankBias>,
    /// Category names of categorical features trained from named input
    /// (pandas categories, Arrow / Parquet string dictionaries), serialized as
    /// XGBoost 3.x `cats`. Named prediction input is re-coded by value with
    /// them. `None` for models trained on integer codes only.
    #[serde(skip)]
    pub categories: Option<std::sync::Arc<crate::category_names::CategoryTable>>,
}

/// The position biases `ti+` / `tj-` of an unbiased LambdaMART model. XGBoost keeps
/// them as `F32Array`s in the objective config; they do not affect predictions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RankBias {
    pub ti_plus: Vec<f32>,
    pub tj_minus: Vec<f32>,
}

impl Model {
    /// Whether any tree has a categorical split.
    pub fn has_categorical_splits(&self) -> bool {
        self.trees.iter().any(Tree::has_categorical)
    }

    /// Set the optional output transform used when predicting from this custom
    /// objective model. `None` keeps the original objective transform.
    pub fn set_prediction_link(&mut self, link: Option<PredictionLink>) -> anyhow::Result<()> {
        if let Some(link) = &link {
            crate::ensure_input!(
                self.custom_objective.is_some(),
                "prediction links are only supported on custom objective models"
            );
            link.validate(self.num_outputs())?;
        }
        self.prediction_link = link;
        Ok(())
    }
}

fn default_scale_pos_weight() -> f32 {
    1.0
}

/// 特征怎么和输入列对上。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SchemaMode {
    /// 按列名绑;`feature_names` 就是规范顺序。输入列序可以不同。
    Named,
    /// 按位置绑;只能校验列数。无表头 CSV 和 numpy 走这条。
    Positional,
}

impl SchemaMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Named => "named",
            Self::Positional => "positional",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "named" => Some(Self::Named),
            "positional" => Some(Self::Positional),
            _ => None,
        }
    }
}

impl Model {
    /// The column binding used for file inputs, or `None` when it cannot be
    /// established safely.
    ///
    /// A recorded `schema_mode` always wins. A model without a record (trained
    /// by XGBoost, or saved by an old FerrisBoost) is bound **by name** only
    /// when it carries a complete list of unique feature names: names say which
    /// column feeds which feature, so a file with another column order still
    /// scores correctly. Without names the only possible binding is positional,
    /// which silently mis-scores a file whose columns are in another order, so
    /// it is never guessed: such a model scores files only after being trained
    /// (or re-saved with names) by a version that records its schema.
    ///
    /// The stored `schema_mode` field is left untouched, so loading and saving
    /// a model does not change its bytes.
    pub fn file_schema_mode(&self) -> Option<SchemaMode> {
        if let Some(mode) = self.schema_mode {
            return Some(mode);
        }
        let names = &self.feature_names;
        if names.is_empty() || names.len() != self.n_features {
            return None;
        }
        let mut seen = std::collections::HashSet::with_capacity(names.len());
        names
            .iter()
            .all(|n| seen.insert(n.as_str()))
            .then_some(SchemaMode::Named)
    }

    /// Ascending, de-duplicated ids of the features that any of the first
    /// `n_trees` trees splits on. Never empty (feature 0 stands in for a model
    /// without splits), so a reader always has one column to count rows by.
    pub fn used_split_features(&self, n_trees: usize) -> Vec<usize> {
        let mut used: Vec<usize> = self.trees[..n_trees.min(self.trees.len())]
            .iter()
            .flat_map(|tree| tree.nodes.iter())
            .filter(|node| !node.is_leaf)
            .map(|node| node.feat as usize)
            .filter(|&feature| feature < self.n_features)
            .collect();
        used.sort_unstable();
        used.dedup();
        if used.is_empty() {
            used.push(0);
        }
        used
    }

    /// Number of outputs per row, one per class or quantile for multi-output models.
    pub fn num_outputs(&self) -> usize {
        self.class_base_margins.len().max(1)
    }

    /// 多分类模型里只属于第 `class` 类的那部分,包装成一个**单输出**模型
    /// (objective 换成恒等链接的 `reg:squarederror`,base_score = 该类的
    /// base margin)。所有单输出预测路径(CPU 分块、GPU、文件)因此不用
    /// 认识多分类:对每类各跑一遍,再按行做 softmax / argmax。
    ///
    /// `n_trees`(总树数的前缀)对应到这一类的前 `ceil((n_trees − class) / K)` 棵。
    pub fn class_view(&self, class: usize) -> Model {
        let k = self.num_outputs();
        assert!(
            class < k,
            "class {class} is out of range for num_class = {k}"
        );
        Model {
            trees: self.trees.iter().skip(class).step_by(k).cloned().collect(),
            base_score: self
                .class_base_margins
                .get(class)
                .copied()
                .unwrap_or(self.base_score),
            objective: Objective::SquaredError,
            n_features: self.n_features,
            best_iteration: None,
            best_score: None,
            feature_names: self.feature_names.clone(),
            schema_mode: self.schema_mode,
            class_base_margins: Vec::new(),
            scale_pos_weight: self.scale_pos_weight,
            feature_types: self.feature_types.clone(),
            rank_bias: None,
            categories: self.categories.clone(),
            custom_objective: self.custom_objective.clone(),
            prediction_link: None,
        }
    }

    /// 只含第 `[begin, end)` **轮**的模型(每轮 `num_outputs()` 棵树),
    /// base_score / objective / 特征信息原样保留。`iteration_range` 的实现。
    pub fn slice_rounds(&self, begin: usize, end: usize) -> Model {
        let k = self.num_outputs();
        assert!(
            begin <= end && end * k <= self.trees.len(),
            "round range is out of bounds"
        );
        Model {
            trees: self.trees[begin * k..end * k].to_vec(),
            base_score: self.base_score,
            objective: self.objective,
            n_features: self.n_features,
            best_iteration: None,
            best_score: None,
            feature_names: self.feature_names.clone(),
            schema_mode: self.schema_mode,
            class_base_margins: self.class_base_margins.clone(),
            scale_pos_weight: self.scale_pos_weight,
            feature_types: self.feature_types.clone(),
            rank_bias: self.rank_bias.clone(),
            categories: self.categories.clone(),
            custom_objective: self.custom_objective.clone(),
            prediction_link: self.prediction_link.clone(),
        }
    }

    /// 总树数前缀 `n_trees` 里属于第 `class` 类的棵数。
    pub fn class_tree_count(&self, n_trees: usize, class: usize) -> usize {
        let k = self.num_outputs();
        let n = n_trees.min(self.trees.len());
        if n <= class {
            0
        } else {
            (n - class).div_ceil(k)
        }
    }

    /// 多分类(也适用于单输出)的原始分数:返回长度 `num_outputs()` 的向量。
    pub fn predict_margins_upto(&self, features: &[f32], n_trees: usize) -> Vec<f32> {
        let k = self.num_outputs();
        if k == 1 {
            return vec![self.predict_margin_upto(features, n_trees)];
        }
        let mut out = self.class_base_margins.clone();
        let n = n_trees.min(self.trees.len());
        for (i, t) in self.trees[..n].iter().enumerate() {
            out[i % k] += t.leaf_value(features);
        }
        out
    }

    /// 原始分数(链接函数**之前**)。训练循环累加的就是这个空间的值。
    ///
    /// 用**全部**树,即使早停记了 best_iteration —— 和 XGBoost 的
    /// `Booster.predict()` 一致(实测 3.4.1 默认就是全部树)。
    pub fn predict_margin(&self, features: &[f32]) -> f32 {
        self.predict_margin_upto(features, self.trees.len())
    }

    /// 只用前 `n_trees` 棵树算原始分数。对应 XGBoost 的
    /// `iteration_range=(0, n_trees)`。
    ///
    /// 早停之后想要"最佳轮次的模型",传 `best_iteration + 1`。
    ///
    /// # Panics
    /// 多分类模型(`num_outputs() > 1`)每行有 K 个输出,标量接口没有意义:
    /// 用 `predict_margins_upto` / `predict_row`。
    pub fn predict_margin_upto(&self, features: &[f32], n_trees: usize) -> f32 {
        assert!(
            self.class_base_margins.is_empty(),
            "multiclass model ({} classes) has no scalar prediction; use predict_margins_upto / predict_row",
            self.num_outputs()
        );
        let n = n_trees.min(self.trees.len());
        let mut acc = crate::train::base_margin(self.objective, self.base_score);
        for t in &self.trees[..n] {
            acc += t.leaf_value(features);
        }
        acc
    }

    /// 和 XGBoost 的 `Booster.predict()` 同义:二分类返回概率,
    /// 回归返回预测值本身。要原始分数用 `predict_margin`。
    ///
    /// # Panics
    /// 多分类模型:用 `predict_row`。
    pub fn predict(&self, features: &[f32]) -> f32 {
        let m = self.predict_margin(features);
        if let Some(link) = &self.prediction_link {
            let mut output = [m];
            link.apply_rows(&mut output, 1).unwrap_or_else(|error| {
                panic!("{error}; use try_predict_row_with_link for a named provider or predict_margin for raw margins")
            });
            output[0]
        } else {
            self.objective.transform(m)
        }
    }

    /// 任意 objective 的一行预测,和 XGBoost `Booster.predict()` 同义:
    /// 单输出返回 `[值]`;`multi:softprob` 返回 K 个概率;`multi:softmax`
    /// 返回 `[类别下标]`。
    pub fn predict_row(&self, features: &[f32]) -> Vec<f32> {
        self.try_predict_row(features).unwrap_or_else(|error| {
            panic!("{error}; use try_predict_row_with_link for a named provider or raw margin APIs")
        })
    }

    /// Fallible counterpart to [`Model::predict_row`]. Named links return an
    /// error until their native executable provider is installed.
    pub fn try_predict_row(&self, features: &[f32]) -> anyhow::Result<Vec<f32>> {
        if self.class_base_margins.is_empty() {
            let margin = self.predict_margin(features);
            if let Some(link) = &self.prediction_link {
                let mut output = [margin];
                link.apply_rows(&mut output, 1)?;
                return Ok(output.to_vec());
            }
            return Ok(vec![self.objective.transform(margin)]);
        }
        let mut m = self.predict_margins_upto(features, self.trees.len());
        if let Some(link) = &self.prediction_link {
            link.apply_rows(&mut m, self.num_outputs())?;
            return Ok(m);
        }
        match self.objective.transform_row(&mut m) {
            Some(class) => Ok(vec![class]),
            None => Ok(m),
        }
    }

    /// Predict with an executable named link supplied by the caller. The
    /// provider runs on the complete raw-margin row and must use the stable
    /// name recorded on this model.
    pub fn try_predict_row_with_link<F>(
        &self,
        features: &[f32],
        provider_name: &str,
        provider: F,
    ) -> anyhow::Result<Vec<f32>>
    where
        F: FnOnce(&mut [f32]) -> anyhow::Result<()>,
    {
        let expected_name = match self.prediction_link.as_ref() {
            Some(PredictionLink::Named(name)) => name,
            Some(_) => anyhow::bail!(
                "model prediction link is not named; use try_predict_row without a provider"
            ),
            None => anyhow::bail!("model has no prediction link provider to apply"),
        };
        anyhow::ensure!(
            expected_name == provider_name,
            "prediction link provider name mismatch: model requires {expected_name:?}, supplied {provider_name:?}"
        );
        let mut output = if self.class_base_margins.is_empty() {
            vec![self.predict_margin(features)]
        } else {
            self.predict_margins_upto(features, self.trees.len())
        };
        let original_len = output.len();
        provider(&mut output)?;
        anyhow::ensure!(
            output.len() == original_len,
            "named prediction link provider changed output shape"
        );
        Ok(output)
    }

    /// 导出成 XGBoost 兼容的 JSON。
    pub fn to_xgboost_json(&self) -> Result<String, serde_json::Error> {
        self.to_xgboost_json_with_threads(0)
    }

    /// XGBoost-style model export: convert independent trees in parallel, then
    /// serialize the single JSON document in its canonical fixed order.
    pub(crate) fn to_xgboost_json_with_threads(
        &self,
        requested: usize,
    ) -> Result<String, serde_json::Error> {
        let workers = model_tree_conversion_workers(
            requested,
            self.trees.len(),
            self.trees.iter().map(Tree::len).sum(),
        );
        let convert = || {
            self.trees
                .par_iter()
                .enumerate()
                .map(|(id, t)| xgb::Tree::from_tree(id as i32, t, self.n_features))
                .collect::<Vec<_>>()
        };
        let trees = if workers == 1 {
            self.trees
                .iter()
                .enumerate()
                .map(|(id, t)| xgb::Tree::from_tree(id as i32, t, self.n_features))
                .collect()
        } else {
            model_tree_pool(workers)?.install(convert)
        };

        let file = xgb::File {
            version: XGB_VERSION,
            learner: xgb::Learner {
                // XGBoost 把早停结果放在 attributes 里,值是**字符串**
                attributes: {
                    let mut a = BTreeMap::new();
                    if let Some(name) = &self.custom_objective {
                        a.insert("ferrisboost_custom_objective".to_owned(), name.clone());
                    }
                    if let Some(link) = &self.prediction_link {
                        let encoded =
                            link.attribute_value(self.num_outputs()).map_err(|error| {
                                unsupported(format_args!("invalid prediction link: {error}"))
                            })?;
                        a.insert("ferrisboost_prediction_link".to_owned(), encoded);
                    }
                    if let Some(b) = self.best_iteration {
                        a.insert("best_iteration".to_string(), b.to_string());
                    }
                    if let Some(s) = self.best_score {
                        a.insert("best_score".to_string(), s.to_string());
                    }
                    // 绑定模式存在 attributes 里:XGBoost 的 JSON 本来就有这个
                    // 自由字段,不需要为它改格式,别的实现读到也只是多一个
                    // 不认识的属性,不会因此读不了模型。
                    if let Some(m) = self.schema_mode {
                        a.insert(
                            "ferrisboost_schema_mode".to_string(),
                            m.as_str().to_string(),
                        );
                    }
                    a
                },
                feature_names: self.feature_names.clone(),
                // 全数值时留空表示"未声明",和以前的字节一致;有类别特征时
                // 逐特征写 "c" / "q",和 XGBoost 一致。
                feature_types: if self.feature_types.iter().any(|&c| c) {
                    (0..self.n_features)
                        .map(|f| {
                            if self.feature_types.get(f).copied().unwrap_or(false) {
                                "c".to_string()
                            } else {
                                "q".to_string()
                            }
                        })
                        .collect()
                } else {
                    Vec::new()
                },
                gradient_booster: xgb::GradientBooster {
                    name: "gbtree".into(),
                    model: xgb::GbTreeModel {
                        cats: self.categories.as_ref().map(|t| t.to_xgb()),
                        gbtree_model_param: xgb::GbTreeModelParam {
                            num_trees: trees.len().to_string(),
                            num_parallel_tree: "1".into(),
                        },
                        iteration_indptr: {
                            // 每轮 K 棵树:indptr 按 K 递增(最后一轮可能不满)。
                            let k = self.num_outputs();
                            let n = trees.len();
                            let mut v: Vec<i32> = (0..n).step_by(k).map(|i| i as i32).collect();
                            v.push(n as i32);
                            v
                        },
                        tree_info: (0..trees.len())
                            .map(|i| (i % self.num_outputs()) as i32)
                            .collect(),
                        trees,
                    },
                },
                learner_model_param: xgb::LearnerModelParam {
                    // base_score 存的是**变换前**空间的值(二分类是概率),
                    // 和 TrainConfig.base_score 同一个空间。XGBoost 自己
                    // 在加载时调 ProbToMargin,这里不能先转 logit。
                    base_score: if self.class_base_margins.is_empty() {
                        self.base_score.to_string()
                    } else {
                        // 多分类:XGBoost 的向量写法 "[a,b,c]"(margin 空间)。
                        format!(
                            "[{}]",
                            self.class_base_margins
                                .iter()
                                .map(|v| v.to_string())
                                .collect::<Vec<_>>()
                                .join(",")
                        )
                    },
                    boost_from_average: "1".into(),
                    // 多分类写 num_class;多分位数是多目标:num_class = 0、
                    // num_target = alpha 个数(XGBoost 的写法)。
                    num_class: if self.objective.is_multiclass() {
                        self.class_base_margins.len().to_string()
                    } else {
                        "0".into()
                    },
                    num_feature: self.n_features.to_string(),
                    num_target: if self.objective.is_multi_quantile() {
                        self.class_base_margins.len().to_string()
                    } else {
                        "1".into()
                    },
                },
                objective: {
                    // Unbiased LambdaMART keeps its position biases in the objective
                    // config; XGBoost writes empty arrays before the first round.
                    let unbiased = self.objective.rank().is_some_and(|(_, p)| p.unbiased);
                    let bias = self.rank_bias.clone().unwrap_or_default();
                    xgb::ObjectiveJson {
                        name: self.objective.name().into(),
                        ti_plus: unbiased.then(|| bias.ti_plus.clone()),
                        tj_minus: unbiased.then_some(bias.tj_minus),
                        rest: self.objective.json_params(self.scale_pos_weight),
                    }
                },
            },
        };
        serde_json::to_string(&file)
    }

    /// 加载 XGBoost 训好的模型。主要用途是预测对拍:同一个模型两边
    /// 各跑一遍,预测值必须逐个对得上。
    pub fn from_xgboost_json(s: &str) -> Result<Self, serde_json::Error> {
        Self::from_xgboost_json_with_threads(s, 0)
    }

    /// Parse the JSON document serially, then convert and validate each tree in
    /// parallel. Indexed collection preserves model order; collecting errors in
    /// a second serial pass deterministically returns the first invalid tree.
    pub(crate) fn from_xgboost_json_with_threads(
        s: &str,
        requested: usize,
    ) -> Result<Self, serde_json::Error> {
        let file: xgb::File = serde_json::from_str(s)?;
        let learner = file.learner;
        let booster = learner.gradient_booster;

        if booster.name != "gbtree" {
            return Err(unsupported(format_args!(
                "only gbtree is supported, this model is {}",
                booster.name
            )));
        }
        let mp = &learner.learner_model_param;
        let objective = match Objective::from_json(&learner.objective.name, &learner.objective.rest)
        {
            Some(o) => o,
            None => {
                return Err(unsupported(format_args!(
                    "objective {} is not supported; supported: {}",
                    learner.objective.name,
                    Objective::supported_names()
                )))
            }
        };
        let num_class_param = parse_param::<i32>("num_class", &mp.num_class)?.max(1) as usize;
        let num_target = if mp.num_target.trim().is_empty() {
            1
        } else {
            parse_param::<i32>("num_target", &mp.num_target)?.max(1) as usize
        };
        // ⚠️ 多目标模型必须拒绝,除非是多分位数的 `reg:quantileerror`(每个 alpha 一个目标,
        // `one_output_per_tree`):当成单目标读会把所有目标的树加在一起,静默给出错的预测。
        if num_target > 1
            && !(objective.is_multi_quantile() && num_target == objective.num_outputs())
        {
            return Err(unsupported(format_args!(
                "multi-target models are not supported (num_target = {num_target}); only \
                 reg:quantileerror with multiple quantile_alpha is supported"
            )));
        }
        let num_class = num_class_param.max(num_target);
        // 多分类(one_output_per_tree)要求第 i 棵树属于第 i % K 类 —— XGBoost
        // 训练出来的就是这个排法;别的排法(比如手工拼接的模型)直接拒绝,
        // 不猜。
        if let Some((i, g)) = booster
            .model
            .tree_info
            .iter()
            .enumerate()
            .find(|&(i, &g)| g as usize != i % num_class)
        {
            return Err(unsupported(format_args!(
                "tree {i} has tree_info = {g}, not {i} % num_class ({num_class}); this output group layout is not supported"
            )));
        }
        for t in &booster.model.trees {
            let leaf = t.tree_param.size_leaf_vector.trim();
            if !leaf.is_empty() && parse_param::<i32>("size_leaf_vector", leaf)? > 1 {
                return Err(unsupported(format_args!(
                    "tree {} has vector leaves (size_leaf_vector = {leaf}); only scalar leaves are supported",
                    t.id
                )));
            }
        }
        if parse_param::<i32>(
            "num_parallel_tree",
            &booster.model.gbtree_model_param.num_parallel_tree,
        )? != 1
        {
            return Err(unsupported(format_args!(
                "num_parallel_tree = {} (random forest mode) is not supported",
                booster.model.gbtree_model_param.num_parallel_tree
            )));
        }

        anyhow_like_check(
            num_class == objective.num_outputs(),
            format_args!(
                "num_class = {num_class} is inconsistent with objective {}",
                learner.objective.name
            ),
        )?;
        let n_features = parse_param::<usize>("num_feature", &mp.num_feature)?;
        let (base_score, class_base_margins) = if num_class > 1 {
            let v = parse_base_score_vector(&mp.base_score)?;
            // XGBoost 老模型可能只存一个标量:按 learner 的规则复制成 K 份。
            let v = if v.len() == 1 {
                vec![v[0]; num_class]
            } else {
                v
            };
            anyhow_like_check(
                v.len() == num_class,
                format_args!(
                    "base_score has {} values, but num_class = {num_class}",
                    v.len()
                ),
            )?;
            (v[0], v)
        } else {
            (parse_base_score(&mp.base_score)?, Vec::new())
        };

        let source_trees = &booster.model.trees;
        let workers = model_tree_conversion_workers(
            requested,
            source_trees.len(),
            source_trees.iter().map(|t| t.left_children.len()).sum(),
        );
        let converted = if workers == 1 {
            source_trees.iter().map(xgb::Tree::to_tree).collect()
        } else {
            model_tree_pool(workers)?.install(|| {
                source_trees
                    .par_iter()
                    .map(xgb::Tree::to_tree)
                    .collect::<Vec<_>>()
            })
        };
        let trees = converted.into_iter().collect::<Result<Vec<_>, _>>()?;

        let feature_types: Vec<bool> = if learner.feature_types.iter().any(|t| t == "c") {
            anyhow_like_check(
                learner.feature_types.len() == n_features,
                format_args!(
                    "feature_types has {} entries, but the model has {n_features} features",
                    learner.feature_types.len()
                ),
            )?;
            learner.feature_types.iter().map(|t| t == "c").collect()
        } else {
            Vec::new()
        };
        let categories = match &booster.model.cats {
            None => None,
            Some(c) => crate::category_names::CategoryTable::from_xgb(c, n_features)
                .and_then(|t| {
                    if let Some(t) = &t {
                        t.check_against(n_features, &feature_types)?;
                    }
                    Ok(t)
                })
                .map_err(|e| unsupported(format_args!("invalid category names (cats): {e}")))?
                .map(std::sync::Arc::new),
        };

        // 闭包没法泛型,两个字段的目标类型不同,分开写
        let attrs = &learner.attributes;
        let custom_objective = attrs.get("ferrisboost_custom_objective").cloned();
        if let Some(name) = &custom_objective {
            anyhow_like_check(
                !name.trim().is_empty(),
                format_args!("custom objective name must not be empty"),
            )?;
            anyhow_like_check(
                crate::custom_objective::CustomObjectiveKind::for_objective(objective).is_some(),
                format_args!(
                    "custom objective model requires scalar, multiclass, or ranking metadata"
                ),
            )?;
        }
        let prediction_link = match attrs.get("ferrisboost_prediction_link") {
            Some(value) => {
                anyhow_like_check(
                    custom_objective.is_some(),
                    format_args!(
                        "ferrisboost_prediction_link requires a ferrisboost custom objective"
                    ),
                )?;
                Some(
                    PredictionLink::from_attribute(value, num_class)
                        .map_err(|error| unsupported(format_args!("{error}")))?,
                )
            }
            None => None,
        };
        Ok(Self {
            custom_objective,
            prediction_link,
            trees,
            base_score,
            objective,
            n_features,
            // 存进去什么就读回什么,save → load → predict 必须保持同一套
            // 绑定语义。属性缺失 = 老模型,`None`,文件预测会明确拒绝。
            feature_names: learner.feature_names.clone(),
            schema_mode: attrs
                .get("ferrisboost_schema_mode")
                .and_then(|s| SchemaMode::parse(s)),
            best_iteration: attrs
                .get("best_iteration")
                .and_then(|v| v.trim().parse::<usize>().ok()),
            best_score: attrs
                .get("best_score")
                .and_then(|v| v.trim().parse::<f32>().ok()),
            class_base_margins,
            rank_bias: match (&learner.objective.ti_plus, &learner.objective.tj_minus) {
                (Some(t), Some(j)) if objective.rank().is_some_and(|(_, p)| p.unbiased) => {
                    Some(RankBias {
                        ti_plus: t.clone(),
                        tj_minus: j.clone(),
                    })
                }
                _ => None,
            },
            scale_pos_weight: Objective::scale_pos_weight_from_json(&learner.objective.rest),
            feature_types,
            categories,
        })
    }
}

/// 把分裂候选的 bin 落成节点上的阈值。
///
/// `bin` 是右边界(`bin_of(v) < bin` 归左),而 `find_bin` 的语义是
/// 「cut 是上界」,于是两边接上就是 `v < cuts[bin - 1]` —— 正好是
/// XGBoost 的判据,不用再做 ±1 的换算。
///
/// 两个端点没有对应的切分点,是「按是否缺失分裂」:
/// - `bin == 0`:非缺失行全走右,阈值取一个不大于任何取值的数
/// - `bin == n_bins`:非缺失行全走左,阈值取一个大于任何取值的数
///
/// 用 `f32::MIN` / `f32::MAX` 而不是 ±inf:JSON 里没有无穷,
/// serde 会把它写成 `null`,XGBoost 读回来直接炸。
///
/// f32::MAX is reserved as the finite upper sentinel. Raw feature inputs equal
/// to it are rejected by the source adapters; otherwise strict raw comparisons
/// would disagree with the nonmissing quantized partition at this boundary.
pub fn split_threshold(cuts: &BinCuts, feat: FeatId, bin: u32) -> f32 {
    let c = cuts.cuts_for(feat);
    if bin == 0 {
        f32::MIN
    } else if bin as usize > c.len() {
        f32::MAX
    } else {
        c[bin as usize - 1]
    }
}

/// `split_threshold` 的逆:把节点上的浮点阈值换回 bin 右边界。
///
/// 训练集和验证集都是量化过的,沿树下降时手里只有 bin 没有原值,
/// 所以要把阈值换算回去比。**不能**直接用 `find_bin(split_cond)`:
/// 右端哨兵 `f32::MAX` 会被算成 `n_bins - 1`,顶上那个 bin 的行就
/// 走错边 —— 训练时它在左边,预测时跑到右边,而且只错这一个 bin,
/// 指标上几乎看不出来。
pub fn split_bin(cuts: &BinCuts, feat: FeatId, split_cond: f32) -> u32 {
    if split_cond == f32::MAX {
        cuts.n_bins(feat) as u32
    } else {
        cuts.find_bin(feat, split_cond) as u32
    }
}

/// 写出去的版本号。字段布局照的是 2.x 的 schema
/// (`iteration_indptr`、`boost_from_average`、`size_leaf_vector = 1`
/// 都是 2.0 才有的),所以版本号也要跟着报 2.x,不然 XGBoost 会走
/// 老版本的兼容分支去找不存在的字段。
const XGB_VERSION: [i32; 3] = [2, 0, 0];

fn unsupported(args: std::fmt::Arguments) -> serde_json::Error {
    serde_json::Error::custom(args)
}

/// base_score 有两种写法,都得吃下:
/// - 1.x / 2.x:裸标量 `"5E-1"`
/// - 3.x:**带方括号的向量** `"[5E-1]"`(多目标留下的形状)
///
/// 实测 3.4.1 加载我们写的裸标量没问题,所以导出仍然写裸标量 ——
/// 往回兼容老版本更划算。
/// `base_score` 的向量写法 `"[a,b,c]"`(也接受标量)。多分类用。
fn parse_base_score_vector(raw: &str) -> Result<Vec<f32>, serde_json::Error> {
    let t = raw.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t);
    let v = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|p| parse_param::<f32>("base_score", p))
        .collect::<Result<Vec<_>, _>>()?;
    if v.is_empty() {
        return Err(unsupported(format_args!("base_score is empty: {raw:?}")));
    }
    Ok(v)
}

fn anyhow_like_check(ok: bool, msg: std::fmt::Arguments) -> Result<(), serde_json::Error> {
    if ok {
        Ok(())
    } else {
        Err(unsupported(msg))
    }
}

fn parse_base_score(raw: &str) -> Result<f32, serde_json::Error> {
    let t = raw.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t);

    let mut parts = inner.split(',').map(str::trim).filter(|s| !s.is_empty());
    let first = parts
        .next()
        .ok_or_else(|| unsupported(format_args!("base_score is empty: {raw:?}")))?;
    if parts.next().is_some() {
        return Err(unsupported(format_args!(
            "base_score is a vector ({raw:?}); multi-target models are not supported"
        )));
    }
    parse_param("base_score", first)
}

/// XGBoost 的参数**全部是字符串**,这是它自己的约定不是笔误。
/// 而且写出来的浮点是 "5E-1" 这种科学计数法,解析要能吃下。
fn parse_param<T: std::str::FromStr>(name: &str, raw: &str) -> Result<T, serde_json::Error> {
    raw.trim().parse::<T>().map_err(|_| {
        unsupported(format_args!(
            "cannot parse value {raw:?} of parameter {name}"
        ))
    })
}

/// XGBoost JSON schema 的镜像。
///
/// 刻意写成一组死板的 struct 而不是操作 `serde_json::Value`:字段名
/// 拼错在这里是编译期错误,在 Value 里是运行时才发现的 None。
mod xgb {
    use super::*;

    #[derive(Serialize, Deserialize)]
    pub struct File {
        pub version: [i32; 3],
        pub learner: Learner,
    }

    #[derive(Serialize, Deserialize)]
    pub struct Learner {
        #[serde(default)]
        pub attributes: BTreeMap<String, String>,
        #[serde(default)]
        pub feature_names: Vec<String>,
        #[serde(default)]
        pub feature_types: Vec<String>,
        pub gradient_booster: GradientBooster,
        pub learner_model_param: LearnerModelParam,
        pub objective: ObjectiveJson,
    }

    #[derive(Serialize, Deserialize)]
    pub struct GradientBooster {
        pub name: String,
        pub model: GbTreeModel,
    }

    #[derive(Serialize, Deserialize)]
    pub struct GbTreeModel {
        /// XGBoost 3.x category names; omitted for models without any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub cats: Option<crate::category_names::XgbCats>,
        pub gbtree_model_param: GbTreeModelParam,
        /// 2.0 才有:每轮的树区间。单目标每轮一棵,就是 0..=n。
        #[serde(default)]
        pub iteration_indptr: Vec<i32>,
        pub tree_info: Vec<i32>,
        pub trees: Vec<Tree>,
    }

    #[derive(Serialize, Deserialize)]
    pub struct GbTreeModelParam {
        pub num_trees: String,
        pub num_parallel_tree: String,
    }

    #[derive(Serialize, Deserialize)]
    pub struct LearnerModelParam {
        pub base_score: String,
        #[serde(default)]
        pub boost_from_average: String,
        pub num_class: String,
        pub num_feature: String,
        #[serde(default)]
        pub num_target: String,
    }

    #[derive(Serialize, Deserialize)]
    pub struct ObjectiveJson {
        pub name: String,
        /// Position biases of unbiased LambdaMART (`F32Array` in XGBoost).
        #[serde(rename = "ti+", default, skip_serializing_if = "Option::is_none")]
        pub ti_plus: Option<Vec<f32>>,
        #[serde(rename = "tj-", default, skip_serializing_if = "Option::is_none")]
        pub tj_minus: Option<Vec<f32>>,
        /// reg_loss_param 之类的东西原样带着走,不解释也不丢。
        #[serde(flatten)]
        pub rest: BTreeMap<String, serde_json::Value>,
    }

    /// 一棵树。XGBoost 存的是**结构数组**(每个字段一个数组,按节点
    /// 下标对齐),不是节点数组 —— 别想当然按 `Vec<Node>` 去读。
    #[derive(Serialize, Deserialize)]
    pub struct Tree {
        pub base_weights: Vec<f32>,
        #[serde(default)]
        pub categories: Vec<i32>,
        #[serde(default)]
        pub categories_nodes: Vec<i32>,
        #[serde(default)]
        pub categories_segments: Vec<i32>,
        #[serde(default)]
        pub categories_sizes: Vec<i32>,
        pub default_left: Vec<u8>,
        pub id: i32,
        pub left_children: Vec<i32>,
        pub loss_changes: Vec<f32>,
        pub parents: Vec<i32>,
        pub right_children: Vec<i32>,
        pub split_conditions: Vec<f32>,
        pub split_indices: Vec<u32>,
        #[serde(default)]
        pub split_type: Vec<u8>,
        pub sum_hessian: Vec<f32>,
        pub tree_param: TreeParam,
    }

    #[derive(Serialize, Deserialize)]
    pub struct TreeParam {
        pub num_deleted: String,
        pub num_feature: String,
        pub num_nodes: String,
        pub size_leaf_vector: String,
    }

    impl Tree {
        pub fn from_tree(id: i32, t: &super::Tree, n_features: usize) -> Self {
            let n = t.nodes.len();
            let mut out = Tree {
                base_weights: Vec::with_capacity(n),
                categories: Vec::new(),
                categories_nodes: Vec::new(),
                categories_segments: Vec::new(),
                categories_sizes: Vec::new(),
                default_left: Vec::with_capacity(n),
                id,
                left_children: Vec::with_capacity(n),
                loss_changes: Vec::with_capacity(n),
                parents: vec![NO_PARENT; n],
                right_children: Vec::with_capacity(n),
                split_conditions: Vec::with_capacity(n),
                split_indices: Vec::with_capacity(n),
                // 0 = 数值分裂,1 = 类别分裂。
                split_type: vec![0; n],
                sum_hessian: Vec::with_capacity(n),
                tree_param: TreeParam {
                    num_deleted: "0".into(),
                    num_feature: n_features.to_string(),
                    num_nodes: n.to_string(),
                    // 标量叶子。2.x 写的是 "1",1.x 写 "0"。
                    size_leaf_vector: "1".into(),
                },
            };

            for (i, node) in t.nodes.iter().enumerate() {
                out.left_children.push(node.left);
                out.right_children.push(node.right);
                out.default_left.push(node.default_left as u8);
                out.loss_changes.push(node.gain);
                out.sum_hessian.push(node.sum_hess);
                if node.is_leaf {
                    // 叶子把值存在 split_conditions 里,这是 XGBoost 的
                    // 存法(节点结构体是个 union),不是偷懒。
                    out.split_conditions.push(node.leaf_value);
                    out.split_indices.push(0);
                    out.base_weights.push(node.leaf_value);
                } else {
                    out.split_conditions.push(node.split_cond);
                    out.split_indices.push(node.feat);
                    out.base_weights.push(0.0);
                    out.parents[node.left as usize] = i as i32;
                    out.parents[node.right as usize] = i as i32;
                    if let Some(words) = &node.cats {
                        let cats = crate::categorical::categories_from_words(words);
                        out.split_type[i] = 1;
                        out.categories_nodes.push(i as i32);
                        out.categories_segments.push(out.categories.len() as i32);
                        out.categories_sizes.push(cats.len() as i32);
                        out.categories.extend(cats.into_iter().map(|c| c as i32));
                    }
                }
            }
            out
        }

        pub fn to_tree(&self) -> Result<super::Tree, serde_json::Error> {
            let n = self.left_children.len();
            let n_features =
                parse_param::<usize>("tree_param.num_feature", &self.tree_param.num_feature)?;
            if n == 0 {
                return Err(unsupported(format_args!(
                    "tree {} has no root node",
                    self.id
                )));
            }
            for (name, len) in [
                ("right_children", self.right_children.len()),
                ("split_conditions", self.split_conditions.len()),
                ("split_indices", self.split_indices.len()),
                ("default_left", self.default_left.len()),
            ] {
                if len != n {
                    return Err(unsupported(format_args!(
                        "tree {}: {name} length {len} does not match node count {n}",
                        self.id
                    )));
                }
            }
            if !self.split_type.is_empty() && self.split_type.len() != n {
                return Err(unsupported(format_args!(
                    "tree {}: split_type length {} does not match node count {n}",
                    self.id,
                    self.split_type.len()
                )));
            }
            if let Some(t) = self.split_type.iter().find(|&&t| t > 1) {
                return Err(unsupported(format_args!(
                    "tree {}: unknown split_type = {t} (0 = numerical, 1 = categorical)",
                    self.id
                )));
            }
            // categories_{nodes,segments,sizes} are parallel arrays over the
            // categorical nodes in ascending node order.
            let n_cat_nodes = self.categories_nodes.len();
            if self.categories_segments.len() != n_cat_nodes
                || self.categories_sizes.len() != n_cat_nodes
            {
                return Err(unsupported(format_args!(
                    "tree {}: categories_nodes / segments / sizes have different lengths",
                    self.id
                )));
            }
            let mut cat_of_node: BTreeMap<usize, Box<[u32]>> = BTreeMap::new();
            for k in 0..n_cat_nodes {
                let node = self.categories_nodes[k];
                let (begin, size) = (self.categories_segments[k], self.categories_sizes[k]);
                let end = begin.checked_add(size);
                let range = match end {
                    Some(end)
                        if begin >= 0 && size >= 0 && end as usize <= self.categories.len() =>
                    {
                        begin as usize..end as usize
                    }
                    _ => {
                        return Err(unsupported(format_args!(
                            "tree {}: category segment [{begin}, +{size}) is out of bounds, categories has {} entries",
                            self.id,
                            self.categories.len()
                        )))
                    }
                };
                if node < 0
                    || node as usize >= n
                    || self.split_type.get(node as usize).copied().unwrap_or(0) != 1
                {
                    return Err(unsupported(format_args!(
                        "tree {}: categories_nodes contains {node}, which is not a categorical split node",
                        self.id
                    )));
                }
                if self.categories[range.clone()].iter().any(|&c| c < 0) {
                    return Err(unsupported(format_args!(
                        "tree {}: node {node} contains a negative category value",
                        self.id
                    )));
                }
                let cats: Vec<u32> = self.categories[range].iter().map(|&c| c as u32).collect();
                // XGBoost's bitset indexes words by category / 32; refuse a
                // category so large that the bitset alone would be absurd.
                if cats.iter().any(|&c| c >= (1 << 24)) {
                    return Err(unsupported(format_args!(
                        "tree {}: node {node} contains a category value above 2^24",
                        self.id
                    )));
                }
                if cat_of_node
                    .insert(
                        node as usize,
                        crate::categorical::words_from_categories(&cats).into_boxed_slice(),
                    )
                    .is_some()
                {
                    return Err(unsupported(format_args!(
                        "tree {}: node {node} appears more than once in categories_nodes",
                        self.id
                    )));
                }
            }
            for (i, &t) in self.split_type.iter().enumerate() {
                if t == 1 && !cat_of_node.contains_key(&i) {
                    return Err(unsupported(format_args!(
                        "tree {}: node {i} is a categorical split but has no category segment",
                        self.id
                    )));
                }
            }

            let mut nodes = Vec::with_capacity(n);
            let mut parents = vec![0u8; n];
            for i in 0..n {
                let (left, right) = (self.left_children[i], self.right_children[i]);
                if left == NO_CHILD {
                    if right != NO_CHILD {
                        return Err(unsupported(format_args!(
                            "tree {}: node {i} has only one child: {left} / {right}",
                            self.id
                        )));
                    }
                    nodes.push(super::Node {
                        leaf_value: self.split_conditions[i],
                        sum_hess: self.sum_hessian.get(i).copied().unwrap_or(0.0),
                        ..super::Node::leaf(self.split_conditions[i], 0.0)
                    });
                    continue;
                }
                if left < 0
                    || right < 0
                    || left as usize >= n
                    || right as usize >= n
                    || left == right
                {
                    return Err(unsupported(format_args!(
                        "tree {}: node {i} has invalid child indices: {left} / {right}",
                        self.id
                    )));
                }
                for child in [left as usize, right as usize] {
                    parents[child] = parents[child].saturating_add(1);
                    if parents[child] > 1 {
                        return Err(unsupported(format_args!(
                            "tree {}: node {child} has multiple parents",
                            self.id
                        )));
                    }
                }
                if self.split_indices[i] as usize >= n_features {
                    return Err(unsupported(format_args!(
                        "tree {}: node {i} feature {} is out of range for {n_features} features",
                        self.id, self.split_indices[i]
                    )));
                }
                nodes.push(super::Node {
                    feat: self.split_indices[i],
                    split_cond: self.split_conditions[i],
                    left,
                    right,
                    default_left: self.default_left[i] != 0,
                    leaf_value: 0.0,
                    is_leaf: false,
                    gain: self.loss_changes.get(i).copied().unwrap_or(0.0),
                    sum_hess: self.sum_hessian.get(i).copied().unwrap_or(0.0),
                    cats: cat_of_node.remove(&i),
                });
            }
            if parents[0] != 0 {
                return Err(unsupported(format_args!(
                    "tree {}: the root node is referenced by another node",
                    self.id
                )));
            }
            let mut seen = vec![false; n];
            let mut stack = vec![0usize];
            while let Some(i) = stack.pop() {
                if std::mem::replace(&mut seen[i], true) {
                    return Err(unsupported(format_args!(
                        "tree {} contains a cycle",
                        self.id
                    )));
                }
                if !nodes[i].is_leaf {
                    stack.push(nodes[i].left as usize);
                    stack.push(nodes[i].right as usize);
                }
            }
            if let Some(i) = seen.iter().position(|&reachable| !reachable) {
                return Err(unsupported(format_args!(
                    "tree {}: node {i} is unreachable from the root",
                    self.id
                )));
            }
            Ok(super::Tree { nodes })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::columns::BinCuts;

    /// 一棵手工的两层树,feat 0 分两次:
    ///
    /// ```text
    ///          x0 < 1.5 ?  (缺失走左)
    ///         /          \
    ///   x1 < 0.5 ?        leaf 3.0
    ///   (缺失走右)
    ///   /       \
    /// leaf 1.0  leaf 2.0
    /// ```
    fn fixture_tree() -> Tree {
        let mut t = Tree::default();
        let root = t.push_leaf(0.0, 10.0);
        let (l, _r) = t.split_leaf(root, 0, 1.5, true, 4.0, 0.0, 6.0, 3.0, 4.0);
        t.split_leaf(l, 1, 0.5, false, 2.0, 1.0, 3.0, 2.0, 3.0);
        t
    }

    fn multiclass_fixture() -> Model {
        let mut m = fixture_model();
        m.trees.clear();
        m.objective = Objective::Softmax { num_class: 3 };
        m.class_base_margins = vec![1.1, 2.2, 3.3];
        m
    }

    #[test]
    fn multiclass_row_prediction_respects_output_groups() {
        let m = multiclass_fixture();
        let x = vec![0.0f32; m.n_features];
        assert_eq!(m.predict_row(&x), vec![2.0]);
        assert_eq!(m.predict_margins_upto(&x, 0), vec![1.1, 2.2, 3.3]);
        let mut p = m.clone();
        p.objective = Objective::Softprob { num_class: 3 };
        let probs = p.predict_row(&x);
        assert_eq!(probs.len(), 3);
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(probs[2] > probs[1] && probs[1] > probs[0]);
    }

    #[test]
    #[should_panic(expected = "multiclass model")]
    fn multiclass_scalar_prediction_is_rejected() {
        let m = multiclass_fixture();
        let x = vec![0.0f32; m.n_features];
        let _ = m.predict_margin(&x);
    }

    fn fixture_model() -> Model {
        Model {
            feature_names: Vec::new(),
            schema_mode: None,
            class_base_margins: Vec::new(),
            scale_pos_weight: 1.0,
            feature_types: Vec::new(),
            rank_bias: None,
            categories: None,
            custom_objective: None,
            prediction_link: None,
            trees: vec![fixture_tree()],
            base_score: 0.5,
            objective: Objective::SquaredError,
            n_features: 2,
            best_iteration: None,
            best_score: None,
        }
    }

    #[test]
    fn prediction_links_are_custom_only_and_round_trip_stably() {
        let mut plain = fixture_model();
        let raw = plain.predict_margin(&[0.0, 0.0]);
        let before = plain.to_xgboost_json().unwrap();
        assert!(plain
            .set_prediction_link(Some(PredictionLink::Identity))
            .is_err());
        assert_eq!(plain.to_xgboost_json().unwrap(), before);

        let mut custom = fixture_model();
        custom.custom_objective = Some("test:square".into());
        custom
            .set_prediction_link(Some(PredictionLink::Sigmoid))
            .unwrap();
        assert_eq!(
            custom.predict(&[0.0, 0.0]).to_bits(),
            Objective::Logistic.transform(raw).to_bits()
        );
        let json = custom.to_xgboost_json().unwrap();
        let doc: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(
            doc["learner"]["attributes"]["ferrisboost_prediction_link"],
            "sigmoid"
        );
        let loaded = Model::from_xgboost_json(&json).unwrap();
        assert_eq!(loaded.prediction_link, Some(PredictionLink::Sigmoid));
        assert_eq!(loaded.to_xgboost_json().unwrap(), json);
    }

    #[test]
    fn named_prediction_link_needs_a_matching_native_provider() {
        let mut custom = fixture_model();
        custom.custom_objective = Some("test:square".into());
        custom
            .set_prediction_link(Some(PredictionLink::Named("test:exp".into())))
            .unwrap();
        assert!(custom.try_predict_row(&[0.0, 0.0]).is_err());
        assert!(custom
            .try_predict_row_with_link(&[0.0, 0.0], "wrong", |_| Ok(()))
            .unwrap_err()
            .to_string()
            .contains("provider name mismatch"));
        let margin = custom.predict_margin(&[0.0, 0.0]);
        let linked = custom
            .try_predict_row_with_link(&[0.0, 0.0], "test:exp", |values| {
                values.iter_mut().for_each(|value| *value = value.exp());
                Ok(())
            })
            .unwrap();
        assert_eq!(linked, vec![margin.exp()]);
        let json = custom.to_xgboost_json().unwrap();
        let doc: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(
            doc["learner"]["attributes"]["ferrisboost_prediction_link"],
            "named:test:exp"
        );
        assert_eq!(
            Model::from_xgboost_json(&json).unwrap().prediction_link,
            Some(PredictionLink::Named("test:exp".into()))
        );
    }

    #[test]
    fn prediction_link_validation_and_model_views_are_explicit() {
        let mut scalar = fixture_model();
        scalar.custom_objective = Some("test:square".into());
        assert!(scalar
            .set_prediction_link(Some(PredictionLink::Softmax))
            .unwrap_err()
            .to_string()
            .contains("at least two outputs"));
        assert!(scalar
            .set_prediction_link(Some(PredictionLink::Named("  ".into())))
            .is_err());

        let mut multi = multiclass_fixture();
        multi.custom_objective = Some("test:multi".into());
        multi
            .set_prediction_link(Some(PredictionLink::Softmax))
            .unwrap();
        assert_eq!(multi.predict_row(&[0.0, 0.0]).len(), 3);
        let slice = multi.slice_rounds(0, 0);
        assert_eq!(slice.prediction_link, multi.prediction_link);
        let view = multi.class_view(0);
        assert_eq!(view.prediction_link, None);
    }

    #[test]
    fn file_schema_mode_binds_by_name_only_with_complete_unique_names() {
        let names = |v: &[&str]| v.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        let mut m = fixture_model();
        // No record, no names (an XGBoost model trained on an array): refused.
        assert_eq!(m.file_schema_mode(), None);
        // No record, complete names (an XGBoost model with feature names): by name.
        m.feature_names = names(&["a", "b"]);
        assert_eq!(m.file_schema_mode(), Some(SchemaMode::Named));
        // Incomplete or duplicate names are not trusted.
        m.feature_names = names(&["a"]);
        assert_eq!(m.file_schema_mode(), None);
        m.feature_names = names(&["a", "a"]);
        assert_eq!(m.file_schema_mode(), None);
        // A recorded mode always wins, whatever the names say.
        m.schema_mode = Some(SchemaMode::Positional);
        assert_eq!(m.file_schema_mode(), Some(SchemaMode::Positional));
        m.feature_names = Vec::new();
        m.schema_mode = Some(SchemaMode::Named);
        assert_eq!(m.file_schema_mode(), Some(SchemaMode::Named));
    }

    #[test]
    fn used_split_features_is_sorted_unique_and_never_empty() {
        let mut m = fixture_model();
        m.n_features = 5;
        assert_eq!(m.used_split_features(1), vec![0, 1]);
        assert_eq!(m.used_split_features(99), vec![0, 1]);
        m.trees.clear();
        assert_eq!(m.used_split_features(0), vec![0]);
        // Splits beyond the declared width are ignored rather than indexed.
        let mut m = fixture_model();
        m.n_features = 1;
        assert_eq!(m.used_split_features(1), vec![0]);
    }

    fn many_tree_model(n_trees: usize) -> Model {
        let mut model = fixture_model();
        model.trees = (0..n_trees)
            .map(|tree_id| {
                let mut tree = fixture_tree();
                let node_count = tree.nodes.len();
                for (node_id, node) in tree.nodes.iter_mut().enumerate() {
                    if node.is_leaf {
                        node.leaf_value += (tree_id * node_count + node_id) as f32 / 1024.0;
                    }
                }
                tree
            })
            .collect();
        model
    }

    #[test]
    fn descends_by_strict_less_than() {
        let t = fixture_tree();
        // 边界上的值:1.5 不小于 1.5,走右
        assert_eq!(t.leaf_value(&[1.5, 0.0]), 3.0);
        assert_eq!(t.leaf_value(&[1.49, 0.0]), 1.0);
        assert_eq!(
            t.leaf_value(&[0.0, 0.5]),
            2.0,
            "0.5 is not less than 0.5, goes right"
        );
        assert_eq!(t.leaf_value(&[0.0, 0.49]), 1.0);
    }

    #[test]
    fn missing_follows_the_learned_direction() {
        let t = fixture_tree();
        // 根节点 default_left = true:缺失走左,再进第二层
        assert_eq!(t.leaf_value(&[f32::NAN, 0.0]), 1.0);
        // 第二层 default_left = false:缺失走右
        assert_eq!(t.leaf_value(&[f32::NAN, f32::NAN]), 2.0);
        assert_eq!(t.leaf_value(&[0.0, f32::NAN]), 2.0);
    }

    #[test]
    fn empty_tree_contributes_nothing() {
        assert_eq!(Tree::default().leaf_value(&[1.0, 2.0]), 0.0);
    }

    #[test]
    fn children_always_come_after_their_parent() {
        // 下降不绕圈就是靠这个不变量。
        let t = fixture_tree();
        for (i, n) in t.nodes.iter().enumerate() {
            if !n.is_leaf {
                assert!(
                    n.left as usize > i,
                    "left child of node {i} comes before it"
                );
                assert!(
                    n.right as usize > i,
                    "right child of node {i} comes before it"
                );
            }
        }
    }

    #[test]
    fn margin_sums_base_and_trees() {
        let mut m = fixture_model();
        m.trees.push(fixture_tree());
        // 回归:base_margin = base_score,两棵一样的树各给 3.0
        assert_eq!(m.predict_margin(&[9.0, 0.0]), 0.5 + 3.0 + 3.0);
        // 回归的 predict 不做变换
        assert_eq!(m.predict(&[9.0, 0.0]), 6.5);
    }

    #[test]
    fn logistic_predict_is_a_probability() {
        let m = Model {
            objective: Objective::Logistic,
            base_score: 0.5, // logit(0.5) = 0 —— 起点是 0 不是 0.5
            ..fixture_model()
        };
        let margin = m.predict_margin(&[9.0, 0.0]);
        assert_eq!(margin, 3.0, "base_score 0.5 should convert to raw margin 0");
        let p = m.predict(&[9.0, 0.0]);
        assert!((p - 1.0 / (1.0 + (-3.0f32).exp())).abs() < 1e-7);
        assert!(p > 0.0 && p < 1.0);
    }

    #[test]
    fn json_round_trips_through_our_own_reader() {
        let m = fixture_model();
        let back = Model::from_xgboost_json(&m.to_xgboost_json().unwrap()).unwrap();

        assert_eq!(back.n_features, m.n_features);
        assert_eq!(back.base_score, m.base_score);
        assert_eq!(back.objective, m.objective);
        assert_eq!(back.trees.len(), 1);
        for row in [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [f32::NAN, 0.5]] {
            assert_eq!(back.predict(&row), m.predict(&row), "row {row:?}");
        }
    }

    #[test]
    fn scale_pos_weight_is_saved_and_loaded() {
        for (obj, spw, text) in [
            (Objective::Logistic, 3.0f32, "3"),
            (Objective::SquaredError, 0.3, "0.3"),
            (Objective::Gamma, 2.5, "2.5"),
        ] {
            let m = Model {
                objective: obj,
                scale_pos_weight: spw,
                feature_types: Vec::new(),
                rank_bias: None,
                categories: None,
                custom_objective: None,
                prediction_link: None,
                ..fixture_model()
            };
            let json = m.to_xgboost_json().unwrap();
            let v: serde_json::Value = serde_json::from_str(&json).unwrap();
            assert_eq!(
                v["learner"]["objective"]["reg_loss_param"]["scale_pos_weight"],
                text
            );
            let back = Model::from_xgboost_json(&json).unwrap();
            assert_eq!(back.scale_pos_weight, spw);
            assert_eq!(back.to_xgboost_json().unwrap(), json);
        }
        // 缺字段(老模型 / 外部模型)读成 1;老的序列化 Model 也能读
        let mut v: serde_json::Value =
            serde_json::from_str(&fixture_model().to_xgboost_json().unwrap()).unwrap();
        v["learner"]["objective"]
            .as_object_mut()
            .unwrap()
            .remove("reg_loss_param");
        assert_eq!(
            Model::from_xgboost_json(&v.to_string())
                .unwrap()
                .scale_pos_weight,
            1.0
        );
        let mut old = serde_json::to_value(fixture_model()).unwrap();
        old.as_object_mut().unwrap().remove("scale_pos_weight");
        let old: Model = serde_json::from_value(old).unwrap();
        assert_eq!(old.scale_pos_weight, 1.0);
        // class_view 带着它走
        let view = Model {
            scale_pos_weight: 4.0,
            feature_types: Vec::new(),
            rank_bias: None,
            categories: None,
            custom_objective: None,
            prediction_link: None,
            ..fixture_model()
        }
        .class_view(0);
        assert_eq!(view.scale_pos_weight, 4.0);
    }

    #[test]
    fn parallel_tree_conversion_is_byte_and_prediction_identical() {
        let model = many_tree_model(257);
        let serial_json = model.to_xgboost_json_with_threads(1).unwrap();
        let parallel_json = model.to_xgboost_json_with_threads(4).unwrap();
        assert_eq!(
            parallel_json.as_bytes(),
            serial_json.as_bytes(),
            "parallel save conversion changed JSON bytes or tree order"
        );

        let serial = Model::from_xgboost_json_with_threads(&serial_json, 1).unwrap();
        let parallel = Model::from_xgboost_json_with_threads(&serial_json, 4).unwrap();
        assert_eq!(
            parallel.to_xgboost_json_with_threads(1).unwrap(),
            serial.to_xgboost_json_with_threads(1).unwrap(),
            "parallel load conversion changed the canonical model or tree order"
        );

        for row in [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [f32::NAN, 0.5]] {
            for upto in [0, 1, 17, 128, 257] {
                assert_eq!(
                    parallel.predict_margin_upto(&row, upto).to_bits(),
                    serial.predict_margin_upto(&row, upto).to_bits(),
                    "row {row:?}, first {upto} trees"
                );
            }
        }
    }

    #[test]
    fn parallel_tree_conversion_reports_the_same_first_error() {
        let mut json: serde_json::Value =
            serde_json::from_str(&many_tree_model(64).to_xgboost_json_with_threads(1).unwrap())
                .unwrap();
        let trees = json["learner"]["gradient_booster"]["model"]["trees"]
            .as_array_mut()
            .unwrap();
        trees[3]["split_indices"][0] = serde_json::json!(99);
        trees[41]["split_indices"][0] = serde_json::json!(100);
        let json = serde_json::to_string(&json).unwrap();

        let serial = Model::from_xgboost_json_with_threads(&json, 1)
            .unwrap_err()
            .to_string();
        let parallel = Model::from_xgboost_json_with_threads(&json, 4)
            .unwrap_err()
            .to_string();
        assert_eq!(parallel, serial);
        assert!(
            serial.contains("tree 3"),
            "must report the first invalid tree: {serial}"
        );
    }

    #[test]
    fn logistic_model_round_trips() {
        let m = Model {
            objective: Objective::Logistic,
            base_score: 0.25,
            ..fixture_model()
        };
        let back = Model::from_xgboost_json(&m.to_xgboost_json().unwrap()).unwrap();
        assert_eq!(back.objective, Objective::Logistic);
        // base_score 存的是概率空间的值,不能在导出时就转成 logit ——
        // 转了的话往返一次就变成 logit(logit(0.25)),悄悄地错。
        assert!((back.base_score - 0.25).abs() < 1e-7);
        assert!((back.predict(&[9.0, 0.0]) - m.predict(&[9.0, 0.0])).abs() < 1e-7);
    }

    #[test]
    fn dump_has_the_shape_xgboost_expects() {
        // 这条锁的是文件结构本身。XGBoost 的加载器按名字取字段,
        // 拼错一个键它就报「找不到」,而我们自己的 reader 是对称的,
        // 光靠 round trip 发现不了。
        let v: serde_json::Value =
            serde_json::from_str(&fixture_model().to_xgboost_json().unwrap()).unwrap();

        assert_eq!(v["version"][0], 2);
        let learner = &v["learner"];
        assert_eq!(learner["gradient_booster"]["name"], "gbtree");
        assert_eq!(learner["objective"]["name"], "reg:squarederror");
        assert_eq!(
            learner["objective"]["reg_loss_param"]["scale_pos_weight"],
            "1"
        );
        // 所有 param 都是字符串,不是数字
        assert_eq!(learner["learner_model_param"]["num_feature"], "2");
        assert_eq!(learner["learner_model_param"]["num_class"], "0");
        assert_eq!(learner["learner_model_param"]["base_score"], "0.5");

        let model = &learner["gradient_booster"]["model"];
        assert_eq!(model["gbtree_model_param"]["num_trees"], "1");
        assert_eq!(model["tree_info"], serde_json::json!([0]));
        assert_eq!(model["iteration_indptr"], serde_json::json!([0, 1]));

        let t = &model["trees"][0];
        assert_eq!(t["tree_param"]["num_nodes"], "5");
        assert_eq!(t["left_children"], serde_json::json!([1, 3, -1, -1, -1]));
        assert_eq!(t["right_children"], serde_json::json!([2, 4, -1, -1, -1]));
        // 根的父亲是哨兵,不是 -1
        assert_eq!(t["parents"], serde_json::json!([NO_PARENT, 0, 0, 1, 1]));
        assert_eq!(t["default_left"], serde_json::json!([1, 0, 0, 0, 0]));
        assert_eq!(t["split_indices"], serde_json::json!([0, 1, 0, 0, 0]));
        // 叶子的值存在 split_conditions 里
        assert_eq!(
            t["split_conditions"],
            serde_json::json!([1.5, 0.5, 3.0, 1.0, 2.0])
        );
        assert_eq!(
            t["sum_hessian"],
            serde_json::json!([10.0, 6.0, 4.0, 3.0, 3.0])
        );
        assert_eq!(
            t["loss_changes"],
            serde_json::json!([4.0, 2.0, 0.0, 0.0, 0.0])
        );
        // 数值分裂,不带类别
        assert_eq!(t["split_type"], serde_json::json!([0, 0, 0, 0, 0]));
        assert_eq!(t["categories"], serde_json::json!([]));
    }

    /// 一个 XGBoost 真实 dump 的样子:参数是字符串、浮点是科学计数法、
    /// 还有我们不认识的字段。都得能吃下去。
    const XGB_DUMP: &str = r#"{
      "version": [2, 0, 3],
      "learner": {
        "attributes": {"best_iteration": "3"},
        "feature_names": [],
        "feature_types": [],
        "gradient_booster": {
          "model": {
            "gbtree_model_param": {"num_parallel_tree": "1", "num_trees": "1"},
            "iteration_indptr": [0, 1],
            "tree_info": [0],
            "trees": [{
              "base_weights": [0E0, -1E0, 5E-1],
              "categories": [], "categories_nodes": [], "categories_segments": [],
              "categories_sizes": [],
              "default_left": [1, 0, 0],
              "id": 0,
              "left_children": [1, -1, -1],
              "loss_changes": [1.25E1, 0E0, 0E0],
              "parents": [2147483647, 0, 0],
              "right_children": [2, -1, -1],
              "split_conditions": [2.5E0, -3E-1, 1.5E-1],
              "split_indices": [1, 0, 0],
              "split_type": [0, 0, 0],
              "sum_hessian": [8E0, 5E0, 3E0],
              "tree_param": {"num_deleted": "0", "num_feature": "3",
                             "num_nodes": "3", "size_leaf_vector": "1"}
            }]
          },
          "name": "gbtree"
        },
        "learner_model_param": {"base_score": "5E-1", "boost_from_average": "1",
                                "num_class": "0", "num_feature": "3", "num_target": "1"},
        "objective": {"name": "binary:logistic", "reg_loss_param": {"scale_pos_weight": "1"}}
      }
    }"#;

    #[test]
    fn reads_a_real_looking_xgboost_dump() {
        let m = Model::from_xgboost_json(XGB_DUMP).unwrap();
        assert_eq!(m.objective, Objective::Logistic);
        assert_eq!(m.n_features, 3);
        assert_eq!(m.base_score, 0.5, "5E-1 must parse as 0.5");
        assert_eq!(m.trees.len(), 1);

        let t = &m.trees[0];
        assert!(!t.nodes[0].is_leaf);
        assert_eq!(t.nodes[0].feat, 1, "split_indices holds the feature ids");
        assert_eq!(t.nodes[0].split_cond, 2.5);
        assert!(t.nodes[0].default_left);
        assert_eq!(t.nodes[0].sum_hess, 8.0);
        assert_eq!(t.nodes[0].gain, 12.5);
        assert!(t.nodes[1].is_leaf);
        assert_eq!(
            t.nodes[1].leaf_value, -0.3,
            "leaf values live in split_conditions"
        );

        // x1 = 2.0 < 2.5 走左;base_score 0.5 → margin 0
        assert_eq!(m.predict_margin(&[0.0, 2.0, 0.0]), -0.3);
        // 缺失走左(default_left)
        assert_eq!(m.predict_margin(&[0.0, f32::NAN, 0.0]), -0.3);
        assert_eq!(m.predict_margin(&[0.0, 9.0, 0.0]), 0.15);
    }

    #[test]
    fn rejects_what_it_cannot_represent() {
        let cases = [
            ("\"num_class\": \"0\"", "\"num_class\": \"3\"", "multiclass"),
            ("\"binary:logistic\"", "\"survival:bogus\"", "objective"),
            (
                "\"num_parallel_tree\": \"1\"",
                "\"num_parallel_tree\": \"4\"",
                "forest",
            ),
            (
                "\"split_type\": [0, 0, 0]",
                "\"split_type\": [1, 0, 0]",
                "categorical split",
            ),
            (
                "\"left_children\": [1, -1, -1]",
                "\"left_children\": [0, -1, -1]",
                "cycle",
            ),
            (
                "\"right_children\": [2, -1, -1]",
                "\"right_children\": [-1, -1, -1]",
                "one-sided child",
            ),
            (
                "\"split_indices\": [1, 0, 0]",
                "\"split_indices\": [3, 0, 0]",
                "out-of-range feature",
            ),
        ];
        for (from, to, what) in cases {
            let broken = XGB_DUMP.replace(from, to);
            assert_ne!(broken, XGB_DUMP, "replacement did not apply: {from}");
            let err =
                Model::from_xgboost_json(&broken).expect_err(&format!("{what} should be rejected"));
            // 报错要说人话,不能是 "invalid type at line 1"
            assert!(!err.to_string().is_empty());
        }
    }

    #[test]
    fn multi_output_models_are_rejected() {
        // 2.x 的多目标模型可能只存一个标量 base_score:光看 base_score 拦不住,
        // 必须看 num_target / tree_info / size_leaf_vector。
        let cases = [
            (
                "\"num_target\": \"1\"",
                "\"num_target\": \"2\"",
                "num_target",
            ),
            ("\"tree_info\": [0]", "\"tree_info\": [1]", "tree_info"),
            (
                "\"size_leaf_vector\": \"1\"",
                "\"size_leaf_vector\": \"2\"",
                "size_leaf_vector",
            ),
        ];
        for (from, to, what) in cases {
            let broken = XGB_DUMP.replace(from, to);
            assert_ne!(broken, XGB_DUMP, "replacement did not apply: {from}");
            let err = Model::from_xgboost_json(&broken).expect_err(what);
            assert!(err.to_string().contains(what), "{what}: {err}");
        }
        // 老模型的 size_leaf_vector 是 "0";没有 num_target 字段也照常加载。
        let old = XGB_DUMP
            .replace("\"size_leaf_vector\": \"1\"", "\"size_leaf_vector\": \"0\"")
            .replace(", \"num_target\": \"1\"", "");
        assert_ne!(old, XGB_DUMP);
        Model::from_xgboost_json(&old).unwrap();
    }

    #[test]
    fn base_score_parses_both_spellings() {
        // 3.x 写成向量,1.x / 2.x 写成标量
        assert_eq!(parse_base_score("[5E-1]").unwrap(), 0.5);
        assert_eq!(parse_base_score("5E-1").unwrap(), 0.5);
        assert_eq!(parse_base_score(" [ -1.5 ] ").unwrap(), -1.5);
        // 多目标:宁可报错,也不能只取第一个悄悄往下跑
        assert!(parse_base_score("[0.1, 0.2]").is_err());
        assert!(parse_base_score("[]").is_err());
        assert!(parse_base_score("abc").is_err());
    }

    #[test]
    fn threshold_matches_find_bin_on_every_boundary() {
        // 这条把 columns.rs 的分箱和 tree.rs 的阈值钉在一起:
        // 对任何值 v 和任何右边界 bin,
        //     find_bin(v) < bin   ⟺   v < split_threshold(bin)
        // 错开一位的话训练和预测就走不同的分支。
        let cuts = BinCuts::new(vec![-2.5, 0.0, 1.5, 7.25], vec![0, 4]);
        let n_bins = cuts.n_bins(0) as u32;
        assert_eq!(n_bins, 5);

        // f32::MAX 不在探针里:见 split_threshold 的文档,右端哨兵是
        // 有限值,v == f32::MAX 是唯一对不上的取值。下面单独断言它。
        let probes = [
            f32::MIN,
            -1e9,
            -3.0,
            -2.5,
            -2.49,
            -0.1,
            0.0,
            0.1,
            1.4,
            1.5,
            1.6,
            7.0,
            7.25,
            7.26,
            1e9,
            f32::MAX / 2.0,
        ];
        for bin in 0..=n_bins {
            let thr = split_threshold(&cuts, 0, bin);
            for v in probes {
                let by_bin = (cuts.find_bin(0, v) as u32) < bin;
                let by_thr = v < thr;
                assert_eq!(by_bin, by_thr, "bin {bin}, v {v}, threshold {thr}");
            }
        }
    }

    #[test]
    fn split_bin_inverts_split_threshold() {
        // 两个方向必须严丝合缝:训练时按 bin 分区,预测时按阈值换回
        // 的 bin 走,错开一位就是"训练和预测走不同的分支"。
        let cuts = BinCuts::new(vec![-2.5, 0.0, 1.5, 7.25], vec![0, 4]);
        for bin in 0..=cuts.n_bins(0) as u32 {
            let thr = split_threshold(&cuts, 0, bin);
            assert_eq!(
                split_bin(&cuts, 0, thr),
                bin,
                "bin {bin} has threshold {thr}"
            );
        }
    }

    #[test]
    fn endpoint_thresholds_send_everyone_one_way() {
        let cuts = BinCuts::new(vec![0.0, 1.0], vec![0, 2]);
        // bin == 0:非缺失全走右
        assert_eq!(split_threshold(&cuts, 0, 0), f32::MIN);
        // bin == n_bins:非缺失全走左
        assert_eq!(split_threshold(&cuts, 0, 3), f32::MAX);
        // 有限值,不是 inf —— inf 会被 serde 写成 null,XGBoost 读不了
        assert!(split_threshold(&cuts, 0, 0).is_finite());
        assert!(split_threshold(&cuts, 0, 3).is_finite());

        // 有限哨兵唯一对不上的地方,钉在这里免得以后被当成 bug 改坏:
        // 判据是 v < thr 走左,而 f32::MAX 不小于 f32::MAX,所以这一行
        // 走右 —— 和训练时的左边不一致。
        assert!(f32::MAX >= split_threshold(&cuts, 0, 3));
    }

    /// Root: categorical on feature 0 with right-going set {1, 4, 33}, default
    /// left; the left child splits numerically on feature 1.
    fn categorical_model() -> Model {
        let mut t = Tree::default();
        let root = t.push_leaf(0.0, 10.0);
        let (l, _r) = t.split_leaf(root, 0, 0.0, true, 4.0, 0.0, 6.0, 3.0, 4.0);
        let mut set = crate::categorical::CatBits::empty();
        for c in [1, 4, 33] {
            set.set(c);
        }
        t.set_categories(root, &set);
        t.split_leaf(l, 1, 0.5, false, 2.0, 1.0, 3.0, 2.0, 3.0);
        let mut m = fixture_model();
        m.trees = vec![t];
        m.feature_types = vec![true, false];
        m
    }

    #[test]
    fn categorical_split_goes_right_for_members_and_left_otherwise() {
        let m = categorical_model();
        let at = |c: f32, n: f32| m.predict_margin(&[c, n]) - m.base_score;
        // Members go right (leaf 3.0), whatever the other feature says.
        for c in [1.0, 4.0, 33.0, 4.9] {
            assert_eq!(at(c, 0.0), 3.0, "category {c}");
        }
        // Others go left, then split on feature 1: < 0.5 -> 1.0, else 2.0.
        assert_eq!(at(0.0, 0.0), 1.0);
        assert_eq!(at(2.0, 9.0), 2.0);
        // Invalid or beyond the bitset: left.
        for c in [-1.0, 500.0, f32::INFINITY, 16_777_216.0] {
            assert_eq!(at(c, 0.0), 1.0, "category {c}");
        }
        // Missing follows default_left (true).
        assert_eq!(at(f32::NAN, 0.0), 1.0);
    }

    #[test]
    fn categorical_model_round_trips_through_xgboost_json() {
        let m = categorical_model();
        let json = m.to_xgboost_json().unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let tree = &v["learner"]["gradient_booster"]["model"]["trees"][0];
        assert_eq!(tree["split_type"], serde_json::json!([1, 0, 0, 0, 0]));
        assert_eq!(tree["categories"], serde_json::json!([1, 4, 33]));
        assert_eq!(tree["categories_nodes"], serde_json::json!([0]));
        assert_eq!(tree["categories_segments"], serde_json::json!([0]));
        assert_eq!(tree["categories_sizes"], serde_json::json!([3]));
        assert_eq!(v["learner"]["feature_types"], serde_json::json!(["c", "q"]));
        let back = Model::from_xgboost_json(&json).unwrap();
        assert_eq!(back.feature_types, vec![true, false]);
        assert_eq!(back.to_xgboost_json().unwrap(), json);
        for c in [-1.0, 0.0, 1.0, 2.0, 4.0, 33.0, 34.0, 99.0, f32::NAN] {
            for n in [0.0, 1.0] {
                assert_eq!(back.predict_margin(&[c, n]), m.predict_margin(&[c, n]));
            }
        }
    }

    #[test]
    fn numeric_models_write_no_feature_types() {
        let json = fixture_model().to_xgboost_json().unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["learner"]["feature_types"], serde_json::json!([]));
    }

    #[test]
    fn malformed_category_metadata_is_rejected() {
        let json = categorical_model().to_xgboost_json().unwrap();
        let broken = |key: &str, value: serde_json::Value| {
            let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
            v["learner"]["gradient_booster"]["model"]["trees"][0][key] = value;
            Model::from_xgboost_json(&v.to_string())
        };
        assert!(broken("categories_sizes", serde_json::json!([9])).is_err());
        assert!(broken("categories_nodes", serde_json::json!([1])).is_err());
        assert!(broken("categories", serde_json::json!([1, -4, 33])).is_err());
    }
}
