// Names that a \p{..} escape accepts, by edition.

package main

import "strings"

// wordSet returns the words of a text, together with those of other sets.
func wordSet(words string, others ...map[string]bool) map[string]bool {
	set := make(map[string]bool)
	for _, other := range others {
		for word := range other {
			set[word] = true
		}
	}
	for _, word := range strings.Fields(words) {
		set[word] = true
	}
	return set
}

func wordSets(editions map[int]string) map[int]map[string]bool {
	sets := make(map[int]map[string]bool, len(editions))
	for ecmaVersion, words := range editions {
		sets[ecmaVersion] = wordSet(words)
	}
	return sets
}

var (
	generalCategoryNames  = wordSet(generalCategories)
	binaryPropertyNames   = wordSets(binaryProperties)
	propertyOfStringNames = wordSet(propertiesOfStrings)
	scriptNames           = wordSets(scripts)
)

// isAddedBy tells if an edition up to ecmaVersion added the name.
func isAddedBy(ecmaVersion int, sets map[int]map[string]bool, name string) bool {
	for added, names := range sets {
		if added <= ecmaVersion && names[name] {
			return true
		}
	}
	return false
}

func isBinaryProperty(name string, ecmaVersion int) bool {
	return generalCategoryNames[name] || isAddedBy(ecmaVersion, binaryPropertyNames, name)
}

func isPropertyOfStrings(name string, ecmaVersion int) bool {
	return ecmaVersion >= 14 && propertyOfStringNames[name]
}

// isPropertyValue tells if the value belongs to the property, and if there is such a property.
func isPropertyValue(name, value string, ecmaVersion int) (valid, known bool) {
	switch name {
	case "General_Category", "gc":
		return generalCategoryNames[value], true
	case "Script", "sc", "Script_Extensions", "scx":
		return isAddedBy(ecmaVersion, scriptNames, value), true
	}
	return false, false
}
