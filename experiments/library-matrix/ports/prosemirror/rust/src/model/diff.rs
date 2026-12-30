use super::Fragment;

/// The first position at which two fragments differ.
pub fn find_diff_start(a: &Fragment, b: &Fragment, mut pos: usize) -> Option<usize> {
    for (child_a, child_b) in a.nodes().iter().zip(b.nodes()) {
        if child_a.ptr_eq(child_b) {
            pos += child_a.node_size();
            continue;
        }
        if !child_a.same_markup(child_b) {
            return Some(pos);
        }
        if let (Some(text_a), Some(text_b)) = (child_a.text(), child_b.text()) {
            if text_a != text_b {
                return Some(pos + text_a.common_prefix(text_b));
            }
        }
        if child_a.content().size() > 0 || child_b.content().size() > 0 {
            let inner = find_diff_start(child_a.content(), child_b.content(), pos + 1);
            if inner.is_some() {
                return inner;
            }
        }
        pos += child_a.node_size();
    }
    (a.child_count() != b.child_count()).then_some(pos)
}

/// The last position at which two fragments differ, in each of them.
pub fn find_diff_end(
    a: &Fragment,
    b: &Fragment,
    mut pos_a: usize,
    mut pos_b: usize,
) -> Option<(usize, usize)> {
    for (child_a, child_b) in a.nodes().iter().rev().zip(b.nodes().iter().rev()) {
        let size = child_a.node_size();
        if !child_a.ptr_eq(child_b) {
            if !child_a.same_markup(child_b) {
                return Some((pos_a, pos_b));
            }
            if let (Some(text_a), Some(text_b)) = (child_a.text(), child_b.text()) {
                if text_a != text_b {
                    let same = text_a.common_suffix(text_b);
                    return Some((pos_a - same, pos_b - same));
                }
            }
            if child_a.content().size() > 0 || child_b.content().size() > 0 {
                let inner =
                    find_diff_end(child_a.content(), child_b.content(), pos_a - 1, pos_b - 1);
                if inner.is_some() {
                    return inner;
                }
            }
        }
        pos_a -= size;
        pos_b -= size;
    }
    (a.child_count() != b.child_count()).then_some((pos_a, pos_b))
}
