package scene

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"matrix/excalidraw/src/lists"
)

// fractional-indexing 3.2: strings that sort between two others. A key is an integer part, whose first
// character gives its length, and a fraction. An empty string stands for no key.

const digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

var smallestInteger = "A" + strings.Repeat("0", 26)

// keysBetween is generateNKeysBetween: count keys in order. Without a bound, they are open on that side.
func keysBetween(a, b string, count int) ([]string, error) {
	if count == 0 {
		return nil, nil
	}
	key, err := keyBetween(a, b)
	if err != nil || count == 1 {
		return []string{key}, err
	}
	if a != "" && b != "" {
		middle := count / 2
		before, err := keysBetween(a, key, middle)
		if err != nil {
			return nil, err
		}
		after, err := keysBetween(key, b, count-middle-1)
		return lists.Concat(before, []string{key}, after), err
	}
	keys := []string{key}
	for len(keys) < count {
		if b == "" {
			key, err = keyBetween(key, "")
		} else {
			key, err = keyBetween("", key)
		}
		if err != nil {
			return nil, err
		}
		keys = append(keys, key)
	}
	if b != "" {
		slices.Reverse(keys)
	}
	return keys, nil
}

// keyBetween is generateKeyBetween.
func keyBetween(a, b string) (string, error) {
	integerA, fractionA, err := parseKey(a)
	if err != nil {
		return "", err
	}
	integerB, fractionB, err := parseKey(b)
	if err != nil {
		return "", err
	}
	switch {
	case a == "" && b == "":
		return "a0", nil
	case a == "":
		if integerB == smallestInteger {
			return withMidpoint(integerB, "", fractionB)
		}
		if integerB < b {
			return integerB, nil
		}
		if previous, ok := decrement(integerB); ok {
			return previous, nil
		}
		return "", errors.New("cannot decrement any more")
	case b == "":
		if next, ok := increment(integerA); ok {
			return next, nil
		}
		return withMidpoint(integerA, fractionA, "")
	case a >= b:
		return "", fmt.Errorf("%s >= %s", a, b)
	case integerA == integerB:
		return withMidpoint(integerA, fractionA, fractionB)
	}
	next, ok := increment(integerA)
	if !ok {
		return "", errors.New("cannot increment any more")
	}
	if next < b {
		return next, nil
	}
	return withMidpoint(integerA, fractionA, "")
}

func withMidpoint(integer, a, b string) (string, error) {
	fraction, err := midpoint(a, b)
	return integer + fraction, err
}

// midpoint returns a fraction between two fractions; without b, between a and 1.
func midpoint(a, b string) (string, error) {
	if b != "" && a >= b {
		return "", fmt.Errorf("%s >= %s", a, b)
	}
	if strings.HasSuffix(a, "0") || strings.HasSuffix(b, "0") {
		return "", errors.New("trailing zero")
	}
	// a counts as followed by zeros.
	common := 0
	for common < len(b) && (common < len(a) && a[common] == b[common] || common >= len(a) && b[common] == '0') {
		common++
	}
	if common > 0 {
		return withMidpoint(b[:common], a[min(common, len(a)):], b[common:])
	}
	digitA, digitB := 0, len(digits)
	if a != "" {
		digitA = strings.IndexByte(digits, a[0])
	}
	if b != "" {
		digitB = strings.IndexByte(digits, b[0])
	}
	if digitB-digitA > 1 {
		middle := (digitA + digitB + 1) / 2 // Half is rounded up.
		return digits[middle : middle+1], nil
	}
	if len(b) > 1 {
		return b[:1], nil
	}
	return withMidpoint(digits[digitA:digitA+1], a[min(1, len(a)):], "")
}

// parseKey returns the integer part and the fraction of a key.
func parseKey(key string) (integer, fraction string, err error) {
	if key == "" {
		return "", "", nil
	}
	length := 0
	switch head := key[0]; {
	case head >= 'a' && head <= 'z':
		length = int(head-'a') + 2
	case head >= 'A' && head <= 'Z':
		length = int('Z'-head) + 2
	default:
		return "", "", fmt.Errorf("invalid order key head: %c", head)
	}
	if length > len(key) || key == smallestInteger || strings.HasSuffix(key[length:], "0") {
		return "", "", fmt.Errorf("invalid order key: %s", key)
	}
	return key[:length], key[length:], nil
}

// step adds a number to the one in text. It fails when all digits are the last one and wrap around.
func step(text string, last byte, by int) (string, bool) {
	wrapped := digits[:1]
	if by < 0 {
		wrapped = digits[len(digits)-1:]
	}
	for i := len(text) - 1; i >= 0; i-- {
		if text[i] != last {
			digit := strings.IndexByte(digits, text[i]) + by
			return text[:i] + digits[digit:digit+1] + strings.Repeat(wrapped, len(text)-i-1), true
		}
	}
	return "", false
}

func increment(integer string) (string, bool) {
	head, rest := integer[0], integer[1:]
	if next, ok := step(rest, 'z', 1); ok {
		return integer[:1] + next, true
	}
	switch {
	case head == 'Z':
		return "a0", true
	case head == 'z':
		return "", false
	case head >= 'a': // A longer number after "a", a shorter one before.
		return string(rune(head+1)) + strings.Repeat("0", len(rest)+1), true
	default:
		return string(rune(head+1)) + strings.Repeat("0", len(rest)-1), true
	}
}

func decrement(integer string) (string, bool) {
	head, rest := integer[0], integer[1:]
	if next, ok := step(rest, '0', -1); ok {
		return integer[:1] + next, true
	}
	switch {
	case head == 'a':
		return "Zz", true
	case head == 'A':
		return "", false
	case head < 'a':
		return string(rune(head-1)) + strings.Repeat("z", len(rest)+1), true
	default:
		return string(rune(head-1)) + strings.Repeat("z", len(rest)-1), true
	}
}
