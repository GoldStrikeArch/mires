package parser

/** Parameters and sub-parameters kept per sequence; more are ignored. */
private const val MAX_LENGTH = 32

/** The numeric parameters of a sequence; -1 stands for an empty sub-parameter. */
class Params {
    private val params = IntArray(MAX_LENGTH)
    private val subParams = IntArray(MAX_LENGTH)
    private var subParamsLength = 0

    /** Start and end of the sub-parameters of each parameter. */
    private val subParamsStart = IntArray(MAX_LENGTH)
    private val subParamsEnd = IntArray(MAX_LENGTH)
    private var rejectDigits = false
    private var rejectSubDigits = false
    private var digitIsSub = false

    var length = 0
        private set

    operator fun get(index: Int) = params[index]

    /** The first parameter, with 0 read as 1. */
    val count get() = maxOf(params[0], 1)

    /** Empty if the parameter has none. */
    fun subParams(index: Int) = subParams.copyOfRange(subParamsStart[index], subParamsEnd[index])

    fun hasSubParams(index: Int) = subParamsEnd[index] > subParamsStart[index]

    fun copy() = Params().also {
        params.copyInto(it.params)
        subParams.copyInto(it.subParams)
        subParamsStart.copyInto(it.subParamsStart)
        subParamsEnd.copyInto(it.subParamsEnd)
        it.length = length
        it.subParamsLength = subParamsLength
    }

    /** Zero default mode: the first parameter is 0 until digits arrive. */
    fun reset() {
        length = 0
        subParamsLength = 0
        rejectDigits = false
        rejectSubDigits = false
        digitIsSub = false
        addParam(0)
    }

    fun addParam(value: Int) {
        digitIsSub = false
        if (length >= MAX_LENGTH) {
            rejectDigits = true
            return
        }
        subParamsStart[length] = subParamsLength
        subParamsEnd[length] = subParamsLength
        params[length++] = value
    }

    fun addSubParam(value: Int) {
        digitIsSub = true
        if (length == 0) return
        if (rejectDigits || subParamsLength >= MAX_LENGTH) {
            rejectSubDigits = true
            return
        }
        subParams[subParamsLength++] = value
        subParamsEnd[length - 1]++
    }

    fun addDigit(digit: Int) {
        val length = if (digitIsSub) subParamsLength else length
        if (rejectDigits || length == 0 || (digitIsSub && rejectSubDigits)) return
        val store = if (digitIsSub) subParams else params
        val current = store[length - 1]
        store[length - 1] = if (current == -1) digit else saturatingAppend(current, digit)
    }
}

/** Appends a decimal digit, up to the largest `Int`. */
fun saturatingAppend(value: Int, digit: Int) =
    if (value > (Int.MAX_VALUE - digit) / 10) Int.MAX_VALUE else value * 10 + digit
