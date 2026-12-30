/// What effects, lifecycles and refs report to the driver.
final List<String> journal = [];

void record(String entry) => journal.add(entry);
