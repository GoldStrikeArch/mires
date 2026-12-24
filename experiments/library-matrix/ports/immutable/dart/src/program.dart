// The seeded program of libraries/immutable/reference.mjs.

import 'immutable_list.dart';
import 'immutable_map.dart';

typedef Program = ({
  int seed,
  int salt,
  String keyStyle,
  int stride,
  int keys,
  int mapOps,
  int listOps,
  int keep,
  bool detail,
});

/// `Math.imul` as an unsigned result: a full product would leave the exact range of a JS number.
int _imul(int a, int b) {
  final high = (a >>> 16) & 0xffff;
  final low = a & 0xffff;
  b &= 0xffffffff;
  return ((((high * b) & 0xffff) << 16) + low * b) & 0xffffffff;
}

/// `(Math.imul(hash, 31) + value) | 0`, exact in a double.
int _mix(int hash, int value) => (hash * 31 + value).toSigned(32);

int _textHash(String text) {
  var hash = 0;
  for (var i = 0; i < text.length; i++) {
    hash = _mix(hash, text.codeUnitAt(i));
  }
  return hash;
}

double Function() _mulberry32(int seed) {
  var state = seed;
  return () {
    state = (state + 0x6d2b79f5) & 0xffffffff;
    var t = _imul(state ^ (state >>> 15), 1 | state);
    t = (t + _imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  };
}

void _runMap(Program input, Object Function(int) key, int Function(Object) keyHash,
    double Function() next, int Function(int) int_, List<List<int>> out) {
  Object randomKey() => key(int_(input.keys));
  var map = ImmutableMap.empty;
  final versions = <ImmutableMap>[];
  var found = 0;
  for (var i = 0; i < input.mapOps; i++) {
    final r = next();
    if (r < 0.6) {
      map = map.set(randomKey(), i);
    } else if (r < 0.8) {
      map = map.remove(randomKey());
    } else if (r < 0.95) {
      found = _mix(found, map.get(randomKey(), -1));
    } else if (r < 0.99) {
      map = map.update(randomKey(), 0, (value) => (value + 1).toSigned(32));
    } else {
      map = map.withMutations((draft) {
        for (var j = 0; j < 32; j++) {
          if (j % 4 == 3) {
            draft.remove(randomKey());
          } else {
            draft.set(randomKey(), i + j);
          }
        }
      });
    }
    if (input.keep > 0 && i % input.keep == 0) versions.add(map);
    if (input.detail) out.add([map.size, found]);
  }
  versions.add(map);
  for (final version in versions) {
    var hits = 0;
    for (var j = 0; j < 16; j++) {
      if (version.has(randomKey())) hits++;
    }
    out.add([version.size, hits]);
  }
  var order = 0;
  map.forEach((value, key) => order = _mix(_mix(order, keyHash(key)), value));
  out.add([map.size, found, order]);
}

void _runList(Program input, double Function() next, int Function(int) int_, List<List<int>> out) {
  final salt = input.salt;
  var list = ImmutableList.empty();
  final versions = <ImmutableList>[];
  var found = 0;
  for (var i = 0; i < input.listOps; i++) {
    final r = next();
    if (r < 0.5) {
      list = list.push((i + salt).toSigned(32));
    } else if (r < 0.75) {
      if (list.size > 0) list = list.set(int_(list.size), (i - salt).toSigned(32));
    } else if (r < 0.9) {
      found = _mix(found, list.size > 0 ? list.get(int_(list.size), -1) : -1);
    } else if (r < 0.94) {
      list = list.pop();
    } else if (r < 0.97) {
      list = list.unshift((-i - salt).toSigned(32));
    } else if (r < 0.99) {
      list = list.shift();
    } else if (r < 0.995) {
      list = list.slice(int_(3), list.size - int_(3));
    } else {
      list = list.withMutations((draft) {
        for (var j = 0; j < 32; j++) {
          draft.push(i + j);
        }
      });
    }
    if (input.keep > 0 && i % input.keep == 0) versions.add(list);
    if (input.detail) out.add([list.size, found]);
  }
  versions.add(list);
  for (final version in versions) {
    var sample = 0;
    for (var j = 0; j < 16; j++) {
      sample = _mix(sample, version.size > 0 ? version.get(int_(version.size), -1) : -1);
    }
    out.add([version.size, sample]);
  }
  var order = 0;
  list.forEach((value) => order = _mix(order, value));
  out.add([list.size, found, order]);
}

List<List<int>> runProgram(Program input) {
  final next = _mulberry32(input.seed);
  int int_(int n) => (next() * n).floor();
  final out = <List<int>>[];
  final salt = input.salt;
  int textKeyHash(Object key) => _textHash(key as String);
  switch (input.keyStyle) {
    case 'int':
      final stride = input.stride;
      _runMap(input, (n) => (_imul(n, stride) + salt).toSigned(32), (key) => key as int, next, int_, out);
    case 'collide':
      // Every key has the same length and the same hash: "Aa" and "BB" hash alike.
      String key(int n) {
        var text = 's$salt-';
        for (var bit = 0; bit < 8; bit++) {
          text += ((n >>> bit) & 1) != 0 ? 'BB' : 'Aa';
        }
        return text;
      }
      _runMap(input, key, textKeyHash, next, int_, out);
    default:
      _runMap(input, (n) => 'k${n + salt}', textKeyHash, next, int_, out);
  }
  _runList(input, next, int_, out);
  return out;
}
