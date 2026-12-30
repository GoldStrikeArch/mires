import '../geometry/platform.dart';

const _range = 2147483648;

/// The random generator of roughjs, which the package also takes its nonces
/// from. A seed is never 0, where roughjs would fall back to Math.random.
final class SeededRandom {
  int seed;

  SeededRandom(this.seed);

  double next() {
    seed = imul(48271, seed);
    return (seed & 0x7fffffff) / _range;
  }
}

final _nonces = SeededRandom(1);

void reseedNonces(int seed) => _nonces.seed = seed;

/// `randomInteger` of @excalidraw/common: a new seed or version nonce.
int nextNonce() => (_nonces.next() * _range).floor();
