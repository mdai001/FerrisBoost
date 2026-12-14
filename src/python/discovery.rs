//! User-facing selectors, without retaining or returning hardware identifiers.
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Adapter = (usize, String, [u8; 16]);
type Row = (String, Option<String>, Option<String>);

fn merge(cuda: Vec<Adapter>, vulkan: Vec<Adapter>) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut matched = vec![false; cuda.len()];
    for (index, name, id) in &vulkan {
        let mut cuda_name = None;
        // An ordinal, a name or an ambiguous ID cannot identify a physical GPU.
        if *id != [0; 16] && vulkan.iter().filter(|v| v.2 == *id).count() == 1 {
            let mut candidates = cuda.iter().enumerate().filter(|(_, c)| c.2 == *id);
            if let (Some((i, c)), None) = (candidates.next(), candidates.next()) {
                matched[i] = true;
                cuda_name = Some(format!("cuda:{}", c.0));
            }
        }
        rows.push((name.clone(), cuda_name, Some(format!("vulkan:{index}"))));
    }
    for ((index, name, _), used) in cuda.into_iter().zip(matched) {
        if !used {
            rows.push((name, Some(format!("cuda:{index}")), None));
        }
    }
    rows
}

#[pyfunction]
pub(super) fn _list_gpus(py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
    #[cfg(feature = "cuda")]
    let cuda = crate::backend::cuda::discover().unwrap_or_default();
    #[cfg(not(feature = "cuda"))]
    let cuda = Vec::new();
    let vk = crate::backend::vulkan::gpu::discover().unwrap_or_default();
    merge(cuda, vk)
        .into_iter()
        .map(|(name, cuda, vulkan)| {
            let item = PyDict::new(py);
            item.set_item("name", name)?;
            item.set_item("cuda", cuda)?;
            item.set_item("vulkan", vulkan)?;
            Ok(item.unbind())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(index: usize, id: u8) -> Adapter {
        (index, "same model".to_owned(), [id; 16])
    }

    #[test]
    fn discovery_matches_only_unique_nonzero_ids() {
        let rows = merge(
            vec![adapter(0, 8), adapter(1, 7), adapter(2, 0)],
            vec![adapter(1, 7), adapter(3, 8), adapter(4, 0)],
        );
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].1.as_deref(), Some("cuda:1"));
        assert_eq!(rows[0].2.as_deref(), Some("vulkan:1"));
        assert_eq!(rows[1].1.as_deref(), Some("cuda:0"));
        assert_eq!(rows[1].2.as_deref(), Some("vulkan:3"));
        assert!(rows[2].1.is_none() && rows[3].2.is_none());
        let one = vec![adapter(0, 3)];
        let dup = vec![adapter(1, 3), adapter(2, 3)];
        assert_eq!(merge(dup.clone(), one.clone()).len(), 3);
        assert_eq!(merge(one.clone(), dup).len(), 3);
        assert_eq!(merge(one.clone(), vec![]).len(), 1);
        assert_eq!(merge(vec![], one).len(), 1);
        assert!(merge(vec![], vec![]).is_empty());
    }
}
