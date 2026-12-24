/// `OwnerID`: an identity. A node with the owner of a `withMutations` session belongs to that
/// session, which changes it in place.
final class Owner {}

/// `MakeRef`: a flag that an update sets for its caller.
final class Ref {
  bool value = false;
}

const shiftStep = 5;
const trieSize = 32;
const mask = 31;

/// The slot of [index], a hash or a raw list index, in a node at [level]. dart2js inlines a shift
/// only when it knows that the count is below 32, hence the redundant mask on the count.
int slotAt(int index, int level) => (index >>> (level & 31)) & mask;

/// The number of raw indices below one slot of a node at [level].
int spanAt(int level) => 1 << (level & 31);
