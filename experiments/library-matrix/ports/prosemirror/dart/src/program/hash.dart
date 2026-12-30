import '../model/model.dart';
import '../transform/transform.dart';
import 'random.dart';

/// The hashes are kept unsigned. `signed` gives the int32 that is reported.
int mix(int h, int v) => (imul(h, 31) + v) & 0xffffffff;

int signed(int h) => (h & 0x7fffffff) - (h & 0x80000000);

int hashString(int h, String s) {
  for (var i = 0; i < s.length; i++) {
    h = mix(h, s.codeUnitAt(i));
  }
  return h;
}

int _hashValue(int h, Json value) => switch (value) {
  JsonNumber(:final value) => mix(h, value),
  JsonString(:final value) => hashString(h, value),
  _ => mix(h, 7),
};

int _hashAttrs(int h, Attrs attrs) => attrs.entries.fold(
  h,
  (h, entry) => _hashValue(hashString(h, entry.key), entry.value),
);

int _hashMark(int h, Mark mark) =>
    _hashAttrs(hashString(h, mark.type.name), mark.attrs);

int hashNode(int h, Node node) {
  h = _hashAttrs(hashString(h, node.type.name), node.attrs);
  h = node.marks.fold(h, _hashMark);
  return node is TextNode
      ? hashString(h, node.text)
      : _hashFragment(h, node.content);
}

int _hashFragment(int h, Fragment fragment) =>
    fragment.content.fold(mix(h, fragment.childCount), hashNode);

int _hashSlice(int h, Slice slice) =>
    mix(mix(_hashFragment(h, slice.content), slice.openStart), slice.openEnd);

int hashStep(int h, Step step) {
  h = step.map.ranges.fold(hashString(h, step.id), mix);
  return switch (step) {
    ReplaceStep(:final slice, :final from, :final to) ||
    ReplaceAroundStep(
      :final slice,
      :final from,
      :final to,
    ) => mix(mix(_hashSlice(h, slice), from), to),
    InlineMarkStep(:final mark, :final from, :final to) => mix(
      mix(_hashMark(h, mark), from),
      to,
    ),
    MarkSetStep(:final steps) => steps.fold(h, hashStep),
    AddNodeMarkStep(:final mark, :final pos) ||
    RemoveNodeMarkStep(:final mark, :final pos) => mix(_hashMark(h, mark), pos),
    AttrStep(:final attr, :final value) ||
    DocAttrStep(
      :final attr,
      :final value,
    ) => _hashValue(hashString(h, attr), value),
  };
}
