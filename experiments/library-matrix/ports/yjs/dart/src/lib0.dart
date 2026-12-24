// The parts of lib0/encoding and lib0/decoding that update format V1 uses, and the format's own
// fields (UpdateEncoderV1, UpdateDecoderV1) on the same objects.

import 'dart:convert';
import 'dart:typed_data';

import 'structs.dart';
import 'value.dart';

/// Scratch memory of the encoders, one per run: lib0's `_strBuffer` and `floatTestBed`. It is
/// always written before it is read.
class Scratch {
  final Uint8List string = Uint8List(30000);
  final ByteData float = ByteData(4);
}

/// `TextEncoder.encodeInto` for a target that is known to be large enough. Returns the number of
/// bytes written; a lone surrogate becomes U+FFFD.
int _encodeInto(String source, Uint8List target) {
  final length = source.length;
  var written = 0;
  for (var i = 0; i < length; i++) {
    var c = source.codeUnitAt(i);
    if (c < 0x80) {
      target[written++] = c;
    } else if (c < 0x800) {
      target[written++] = 0xc0 | (c >>> 6);
      target[written++] = 0x80 | (c & 0x3f);
    } else {
      if (c >= 0xd800 && c <= 0xdfff) {
        final next = c < 0xdc00 && i + 1 < length ? source.codeUnitAt(i + 1) : 0;
        if (next >= 0xdc00 && next <= 0xdfff) {
          c = 0x10000 + ((c - 0xd800) << 10) + (next - 0xdc00);
          i++;
          target[written++] = 0xf0 | (c >>> 18);
          target[written++] = 0x80 | ((c >>> 12) & 0x3f);
          target[written++] = 0x80 | ((c >>> 6) & 0x3f);
          target[written++] = 0x80 | (c & 0x3f);
          continue;
        }
        c = 0xfffd;
      }
      target[written++] = 0xe0 | (c >>> 12);
      target[written++] = 0x80 | ((c >>> 6) & 0x3f);
      target[written++] = 0x80 | (c & 0x3f);
    }
  }
  return written;
}

class Encoder {
  int cpos = 0;
  Uint8List cbuf = Uint8List(100);
  final List<Uint8List> bufs = [];
  final Scratch scratch;

  Encoder(this.scratch);

  int get length {
    var length = cpos;
    for (var i = 0; i < bufs.length; i++) {
      length += bufs[i].length;
    }
    return length;
  }

  Uint8List toUint8List() {
    final bytes = Uint8List(length);
    var position = 0;
    for (var i = 0; i < bufs.length; i++) {
      final buffer = bufs[i];
      bytes.setAll(position, buffer);
      position += buffer.length;
    }
    bytes.setAll(position, Uint8List.sublistView(cbuf, 0, cpos));
    return bytes;
  }

  /// Makes room for [length] contiguous bytes.
  void verifyLength(int length) {
    final bufferLength = cbuf.length;
    if (bufferLength - cpos < length) {
      bufs.add(Uint8List.sublistView(cbuf, 0, cpos));
      cbuf = Uint8List((bufferLength > length ? bufferLength : length) * 2);
      cpos = 0;
    }
  }

  void write(int byte) {
    final bufferLength = cbuf.length;
    if (cpos == bufferLength) {
      bufs.add(cbuf);
      cbuf = Uint8List(bufferLength * 2);
      cpos = 0;
    }
    cbuf[cpos++] = byte;
  }

  void writeVarUint(int number) {
    while (number > 0x7f) {
      write(0x80 | (0x7f & number));
      number = number >>> 7;
    }
    write(0x7f & number);
  }

  /// [value] is an integer of at most 31 bits, or negative zero, whose sign is kept.
  void writeVarInt(double value) {
    final isNegative = value.isNegative;
    var number = value.abs().toInt();
    write((number > 0x3f ? 0x80 : 0) | (isNegative ? 0x40 : 0) | (0x3f & number));
    number = number >>> 6;
    while (number > 0) {
      write((number > 0x7f ? 0x80 : 0) | (0x7f & number));
      number = number >>> 7;
    }
  }

  void writeVarString(String string) {
    final buffer = scratch.string;
    if (string.length < buffer.length / 3) {
      final written = _encodeInto(string, buffer);
      writeVarUint(written);
      for (var i = 0; i < written; i++) {
        write(buffer[i]);
      }
    } else {
      writeVarBytes(utf8.encode(string));
    }
  }

  void writeBytes(Uint8List bytes) {
    final bufferLength = cbuf.length;
    final room = bufferLength - cpos;
    final leftLength = room < bytes.length ? room : bytes.length;
    final rightLength = bytes.length - leftLength;
    cbuf.setAll(cpos, Uint8List.sublistView(bytes, 0, leftLength));
    cpos += leftLength;
    if (rightLength > 0) {
      bufs.add(cbuf);
      cbuf = Uint8List(bufferLength * 2 > rightLength ? bufferLength * 2 : rightLength);
      cbuf.setAll(0, Uint8List.sublistView(bytes, leftLength));
      cpos = rightLength;
    }
  }

  void writeVarBytes(Uint8List bytes) {
    writeVarUint(bytes.length);
    writeBytes(bytes);
  }

  ByteData _writeOnByteData(int length) {
    verifyLength(length);
    final view = ByteData.sublistView(cbuf, cpos, cpos + length);
    cpos += length;
    return view;
  }

  void writeFloat32(double number) => _writeOnByteData(4).setFloat32(0, number);

  void writeFloat64(double number) => _writeOnByteData(8).setFloat64(0, number);

  bool _isFloat32(double number) {
    scratch.float.setFloat32(0, number);
    return scratch.float.getFloat32(0) == number;
  }

  void writeAny(Value data) {
    switch (data) {
      case StringValue():
        write(119);
        writeVarString(data.value);
      case NumberValue(value: final number):
        if (number.abs() <= 0x7fffffff && number.floorToDouble() == number) {
          write(125);
          writeVarInt(number);
        } else if (_isFloat32(number)) {
          write(124);
          writeFloat32(number);
        } else {
          write(123);
          writeFloat64(number);
        }
      case NullValue():
        write(126);
      case ArrayValue(:final items):
        write(117);
        writeVarUint(items.length);
        for (var i = 0; i < items.length; i++) {
          writeAny(items[i]);
        }
      case ObjectValue(:final keys, :final values):
        write(118);
        writeVarUint(keys.length);
        for (var i = 0; i < keys.length; i++) {
          writeVarString(keys[i]);
          writeAny(values[i]);
        }
      case BoolValue():
        write(data.value ? 120 : 121);
      case UndefinedValue():
        write(127);
      default:
        throw StateError('a shared type is not plain data');
    }
  }

  void writeId(ID id) {
    writeVarUint(id.client);
    writeVarUint(id.clock);
  }

  void writeParentInfo(bool isRootKey) => writeVarUint(isRootKey ? 1 : 0);
}

class Decoder {
  final Uint8List bytes;
  int position = 0;

  Decoder(this.bytes);

  int readUint8() => bytes[position++];

  /// Every number of the format is below 2^31 here.
  int readVarUint() {
    final bytes = this.bytes;
    final length = bytes.length;
    var number = 0;
    var shift = 0;
    while (position < length) {
      final r = bytes[position++];
      number |= (r & 0x7f) << shift;
      shift += 7;
      if (r < 0x80) return number;
    }
    throw StateError('Unexpected end of array');
  }

  double readVarInt() {
    final bytes = this.bytes;
    var r = bytes[position++];
    var number = r & 0x3f;
    var shift = 6;
    final sign = (r & 0x40) > 0 ? -1.0 : 1.0;
    if ((r & 0x80) == 0) return sign * number;
    final length = bytes.length;
    while (position < length) {
      r = bytes[position++];
      number |= (r & 0x7f) << shift;
      shift += 7;
      if (r < 0x80) return sign * number;
    }
    throw StateError('Unexpected end of array');
  }

  String readVarString() {
    final length = readVarUint();
    final start = position;
    position = start + length;
    return utf8.decoder.convert(bytes, start, position);
  }

  ByteData _readByteData(int length) {
    final view = ByteData.sublistView(bytes, position, position + length);
    position += length;
    return view;
  }

  Value readAny() {
    switch (readUint8()) {
      case 127:
        return const UndefinedValue();
      case 126:
        return const NullValue();
      case 125:
        return NumberValue(readVarInt());
      case 124:
        return NumberValue(_readByteData(4).getFloat32(0));
      case 123:
        return NumberValue(_readByteData(8).getFloat64(0));
      case 121:
        return const BoolValue(false);
      case 120:
        return const BoolValue(true);
      case 119:
        return StringValue(readVarString());
      case 118:
        final length = readVarUint();
        final keys = <String>[];
        final values = <Value>[];
        for (var i = 0; i < length; i++) {
          keys.add(readVarString());
          values.add(readAny());
        }
        return ObjectValue(keys, values);
      case 117:
        final length = readVarUint();
        final items = <Value>[];
        for (var i = 0; i < length; i++) {
          items.add(readAny());
        }
        return ArrayValue(items);
      default:
        throw StateError('Unexpected type of value');
    }
  }

  ID readId() {
    final client = readVarUint();
    return ID(client, readVarUint());
  }

  bool readParentInfo() => readVarUint() == 1;
}
