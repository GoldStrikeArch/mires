import 'fragment.dart';
import 'node.dart';

bool _isHighSurrogate(int unit) => unit >= 0xd800 && unit < 0xdc00;
bool _isLowSurrogate(int unit) => unit >= 0xdc00 && unit < 0xe000;

/// The first position where two fragments differ, or null if they are equal.
int? findDiffStart(Fragment a, Fragment b, [int pos = 0]) {
  for (var i = 0; ; i++) {
    if (i == a.childCount || i == b.childCount) {
      return a.childCount == b.childCount ? null : pos;
    }
    final childA = a.child(i);
    final childB = b.child(i);
    if (identical(childA, childB)) {
      pos += childA.nodeSize;
      continue;
    }
    if (!childA.sameMarkup(childB)) return pos;
    if (childA is TextNode &&
        childB is TextNode &&
        childA.text != childB.text) {
      return pos + _commonStart(childA.text, childB.text);
    }
    if (childA.content.size > 0 || childB.content.size > 0) {
      final inner = findDiffStart(childA.content, childB.content, pos + 1);
      if (inner != null) return inner;
    }
    pos += childA.nodeSize;
  }
}

int _commonStart(String a, String b) {
  var i = 0;
  while (i < a.length && i < b.length && a.codeUnitAt(i) == b.codeUnitAt(i)) {
    i++;
  }
  final splitsPair =
      i > 0 &&
      i < a.length &&
      i < b.length &&
      _isHighSurrogate(a.codeUnitAt(i - 1)) &&
      _isLowSurrogate(a.codeUnitAt(i));
  return splitsPair ? i - 1 : i;
}

/// The last position where two fragments differ, in each of them.
({int a, int b})? findDiffEnd(Fragment a, Fragment b, int posA, int posB) {
  for (var iA = a.childCount, iB = b.childCount; ;) {
    if (iA == 0 || iB == 0) return iA == iB ? null : (a: posA, b: posB);
    final childA = a.child(--iA);
    final childB = b.child(--iB);
    final size = childA.nodeSize;
    if (identical(childA, childB)) {
      posA -= size;
      posB -= size;
      continue;
    }
    if (!childA.sameMarkup(childB)) return (a: posA, b: posB);
    if (childA is TextNode &&
        childB is TextNode &&
        childA.text != childB.text) {
      final same = _commonEnd(childA.text, childB.text);
      return (a: posA - same, b: posB - same);
    }
    if (childA.content.size > 0 || childB.content.size > 0) {
      final inner = findDiffEnd(
        childA.content,
        childB.content,
        posA - 1,
        posB - 1,
      );
      if (inner != null) return inner;
    }
    posA -= size;
    posB -= size;
  }
}

int _commonEnd(String a, String b) {
  var iA = a.length;
  var iB = b.length;
  while (iA > 0 && iB > 0 && a.codeUnitAt(iA - 1) == b.codeUnitAt(iB - 1)) {
    iA--;
    iB--;
  }
  final splitsPair =
      iA > 0 &&
      iB > 0 &&
      iA < a.length &&
      _isHighSurrogate(a.codeUnitAt(iA - 1)) &&
      _isLowSurrogate(a.codeUnitAt(iA));
  return a.length - iA - (splitsPair ? 1 : 0);
}
