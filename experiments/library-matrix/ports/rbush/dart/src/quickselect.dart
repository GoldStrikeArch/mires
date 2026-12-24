// quickselect 3.0.0: rearranges items so that all items in [left, k] are the smallest.

import 'dart:math';

typedef Compare<T> = double Function(T a, T b);

void quickselect<T>(List<T> arr, int k, int left, int right, Compare<T> compare) {
  while (right > left) {
    if (right - left > 600) {
      final n = right - left + 1;
      final m = k - left + 1;
      final z = log(n);
      final s = 0.5 * exp(2 * z / 3);
      final sd = 0.5 * sqrt(z * s * (n - s) / n) * (m - n / 2 < 0 ? -1 : 1);
      final newLeft = max(left, (k - m * s / n + sd).floor());
      final newRight = min(right, (k + (n - m) * s / n + sd).floor());
      quickselect(arr, k, newLeft, newRight, compare);
    }

    final t = arr[k];
    var i = left;
    var j = right;

    _swap(arr, left, k);
    if (compare(arr[right], t) > 0) _swap(arr, left, right);

    while (i < j) {
      _swap(arr, i, j);
      i++;
      j--;
      while (compare(arr[i], t) < 0) {
        i++;
      }
      while (compare(arr[j], t) > 0) {
        j--;
      }
    }

    if (compare(arr[left], t) == 0) {
      _swap(arr, left, j);
    } else {
      j++;
      _swap(arr, j, right);
    }

    if (j <= k) left = j + 1;
    if (k <= j) right = j - 1;
  }
}

void _swap<T>(List<T> arr, int i, int j) {
  final tmp = arr[i];
  arr[i] = arr[j];
  arr[j] = tmp;
}

/// Sorts an array so that items come in groups of n unsorted items, with groups sorted between
/// each other; combines selection with a binary divide and conquer approach.
void multiSelect<T>(List<T> arr, int left, int right, int n, Compare<T> compare) {
  final stack = [left, right];
  while (stack.isNotEmpty) {
    right = stack.removeLast();
    left = stack.removeLast();

    if (right - left <= n) continue;

    final mid = left + ((right - left) / n / 2).ceil() * n;
    quickselect(arr, mid, left, right, compare);

    stack
      ..add(left)
      ..add(mid)
      ..add(mid)
      ..add(right);
  }
}
