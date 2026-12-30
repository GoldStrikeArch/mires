import 'errors.dart';
import 'json.dart';
import 'schema.dart';

/// A piece of information that is attached to a node, such as emphasis or a
/// link.
final class Mark {
  final MarkType type;
  final Attrs attrs;

  Mark(this.type, this.attrs);

  static const none = <Mark>[];

  factory Mark.fromJson(Schema schema, Json? json) {
    if (json is! JsonObject) {
      throw const ProseMirrorException('Invalid input for Mark.fromJSON');
    }
    final name = json.string('type');
    final type = schema.marks[name];
    if (type == null) {
      throw ProseMirrorException('There is no mark type $name in this schema');
    }
    return type.create(attrsFromJson(json['attrs']));
  }

  /// The set with this mark added, in the order of the schema and without the
  /// marks it excludes.
  List<Mark> addToSet(List<Mark> set) {
    List<Mark>? copy;
    var placed = false;
    for (final (i, other) in set.indexed) {
      if (eq(other)) return set;
      if (type.excludes(other.type)) {
        copy ??= set.sublist(0, i);
      } else if (other.type.excludes(type)) {
        return set;
      } else {
        if (!placed && other.type.rank > type.rank) {
          copy ??= set.sublist(0, i);
          copy.add(this);
          placed = true;
        }
        copy?.add(other);
      }
    }
    copy ??= set.toList();
    if (!placed) copy.add(this);
    return copy;
  }

  List<Mark> removeFromSet(List<Mark> set) {
    final index = set.indexWhere(eq);
    return index < 0 ? set : (set.toList()..removeAt(index));
  }

  bool isInSet(List<Mark> set) => set.any(eq);

  bool eq(Mark other) =>
      identical(this, other) ||
      identical(type, other.type) && sameFields(attrs, other.attrs);

  Json toJson() => JsonObject({
    'type': JsonString(type.name),
    if (attrs.isNotEmpty) 'attrs': JsonObject(attrs),
  });

  static bool sameSet(List<Mark> a, List<Mark> b) {
    if (identical(a, b)) return true;
    if (a.length != b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (!a[i].eq(b[i])) return false;
    }
    return true;
  }

  static List<Mark> setFrom(List<Mark>? marks) => marks == null || marks.isEmpty
      ? none
      : (marks.toList()..sort((a, b) => a.type.rank - b.type.rank));
}
