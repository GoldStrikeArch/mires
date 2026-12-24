//! quickselect 3.0.0.

use alloc::rc::Rc;
use alloc::vec;

/// Rearranges `arr` so that all items in `[left, k]` are the smallest.
pub fn quickselect<T, F>(arr: &mut [Rc<T>], k: usize, mut left: usize, mut right: usize, compare: F)
where
    F: Fn(&T, &T) -> f64 + Copy,
{
    while right > left {
        if right - left > 600 {
            let n = (right - left + 1) as f64;
            let m = (k - left + 1) as f64;
            let z = n.ln();
            let s = 0.5 * (2.0 * z / 3.0).exp();
            let sign = if m - n / 2.0 < 0.0 { -1.0 } else { 1.0 };
            let sd = 0.5 * (z * s * (n - s) / n).sqrt() * sign;
            let kf = k as f64;
            // A negative bound saturates to 0, which `left` also bounds.
            let new_left = left.max((kf - m * s / n + sd).floor() as usize);
            let new_right = right.min((kf + (n - m) * s / n + sd).floor() as usize);
            quickselect(arr, k, new_left, new_right, compare);
        }

        let t = Rc::clone(&arr[k]);
        let mut i = left;
        let mut j = right;

        arr.swap(left, k);
        if compare(&arr[right], &t) > 0.0 {
            arr.swap(left, right);
        }

        while i < j {
            arr.swap(i, j);
            i += 1;
            j -= 1;
            while compare(&arr[i], &t) < 0.0 {
                i += 1;
            }
            while compare(&arr[j], &t) > 0.0 {
                j -= 1;
            }
        }

        if compare(&arr[left], &t) == 0.0 {
            arr.swap(left, j);
        } else {
            j += 1;
            arr.swap(j, right);
        }

        if j <= k {
            left = j + 1;
        }
        if k <= j {
            // The pivot can only end at index 0 when `k` is 0, which ends the selection.
            let Some(before) = j.checked_sub(1) else {
                return;
            };
            right = before;
        }
    }
}

/// Sorts `arr` so that items come in groups of `n` unsorted items, with groups sorted between each
/// other; combines selection with a binary divide and conquer approach.
pub fn multi_select<T, F>(arr: &mut [Rc<T>], left: usize, right: usize, n: usize, compare: F)
where
    F: Fn(&T, &T) -> f64 + Copy,
{
    let mut stack = vec![left, right];
    while let (Some(right), Some(left)) = (stack.pop(), stack.pop()) {
        if right - left <= n {
            continue;
        }

        let mid = left + ((right - left) as f64 / n as f64 / 2.0).ceil() as usize * n;
        quickselect(arr, mid, left, right, compare);

        stack.extend([left, mid, mid, right]);
    }
}
