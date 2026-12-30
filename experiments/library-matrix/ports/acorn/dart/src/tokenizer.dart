// The tokenizer: white space, comments, punctuation and words. Literals are in literals.dart.

import 'ast.dart';
import 'char_codes.dart';
import 'chars.dart';
import 'contexts.dart';
import 'literals.dart';
import 'parser.dart';
import 'tokens.dart';

extension Tokenizer on Parser {
  /// Moves to the next token. [keywordIsName] is set where the current keyword is used as a name.
  void next({bool keywordIsName = false}) {
    if (!keywordIsName && type.keyword != null && containsEsc) {
      raise(start, 'Escape sequence in keyword ${type.keyword}');
    }
    lastTokEnd = end;
    lastTokStart = start;
    lastTokEndLoc = endLoc;
    lastTokStartLoc = startLoc;
    nextToken();
  }

  void nextToken() {
    final inTemplate = curContext == TokContext.template;
    if (!inTemplate) _skipSpace();
    start = pos;
    if (options.locations) startLoc = curPosition();
    if (pos >= input.length) {
      finishToken(Token.eof);
    } else if (inTemplate) {
      tryReadTemplateToken();
    } else {
      _readToken(fullCodeAt(pos));
    }
  }

  void _readToken(int code) {
    if (isIdentifierStart(code, astral: ecmaVersion >= 6) || code == $backslash) {
      _readWord();
    } else {
      _getTokenFromCode(code);
    }
  }

  void finishToken(Token type, [String value = '']) {
    end = pos;
    if (options.locations) endLoc = curPosition();
    final prevType = this.type;
    this.type = type;
    this.value = value;
    updateContext(prevType);
  }

  // White space and comments

  /// Counts the line break that ends at the current position.
  void startLine() {
    if (options.locations) {
      curLine++;
      lineStart = pos;
    }
  }

  void _skipBlockComment() {
    final startLoc = curPosition();
    final start = pos;
    pos += 2;
    final end = input.indexOf('*/', pos);
    if (end == -1) raise(pos - 2, 'Unterminated comment');
    pos = end + 2;
    if (options.locations) {
      for (var next = nextLineBreak(input, start, pos); next != -1; next = nextLineBreak(input, next, pos)) {
        curLine++;
        lineStart = next;
      }
    }
    _addComment(start + 2, end, start, startLoc, isBlock: true);
  }

  void skipLineComment(int startSkip) {
    final start = pos;
    final startLoc = curPosition();
    pos += startSkip;
    while (pos < input.length && !isNewLine(input.codeUnitAt(pos))) {
      pos++;
    }
    _addComment(start + startSkip, pos, start, startLoc, isBlock: false);
  }

  void _addComment(int textStart, int textEnd, int start, Position? startLoc, {required bool isBlock}) {
    if (!options.comments) return;
    final endLoc = curPosition();
    final loc = startLoc != null && endLoc != null ? SourceLocation(startLoc, endLoc) : null;
    final range = options.ranges ? SourceRange(start, pos) : null;
    comments.add(Comment(input.substring(textStart, textEnd), start, pos, loc, range, isBlock: isBlock));
  }

  void _skipSpace() {
    while (pos < input.length) {
      final code = input.codeUnitAt(pos);
      if (code == $space || code == $nbsp) {
        pos++;
      } else if (isNewLine(code)) {
        pos += code == $cr && codeAt(pos + 1) == $lf ? 2 : 1;
        startLine();
      } else if (code == $slash) {
        switch (codeAt(pos + 1)) {
          case $asterisk:
            _skipBlockComment();
          case $slash:
            skipLineComment(2);
          default:
            return;
        }
      } else if (code >= $tab && code <= $cr || isNonAsciiWhitespace(code)) {
        pos++;
      } else {
        return;
      }
    }
  }

  /// Skips a `<!--` or `-->` comment and reads the token after it instead.
  void _skipHtmlComment(int startSkip) {
    skipLineComment(startSkip);
    _skipSpace();
    nextToken();
  }

  // Punctuation

  void _finishOp(Token type, int size) {
    final text = input.substring(pos, pos + size);
    pos += size;
    finishToken(type, text);
  }

  void _finishPunctuation(Token type, [int size = 1]) {
    pos += size;
    finishToken(type);
  }

  Never _unexpectedCharacter(int code) => raise(pos, "Unexpected character '${String.fromCharCode(code)}'");

  void _getTokenFromCode(int code) {
    switch (code) {
      case $dot:
        _readTokenDot();
      case $openParen:
        _finishPunctuation(Token.parenL);
      case $closeParen:
        _finishPunctuation(Token.parenR);
      case $semicolon:
        _finishPunctuation(Token.semi);
      case $comma:
        _finishPunctuation(Token.comma);
      case $openBracket:
        _finishPunctuation(Token.bracketL);
      case $closeBracket:
        _finishPunctuation(Token.bracketR);
      case $openBrace:
        _finishPunctuation(Token.braceL);
      case $closeBrace:
        _finishPunctuation(Token.braceR);
      case $colon:
        _finishPunctuation(Token.colon);
      case $backquote when ecmaVersion >= 6:
        _finishPunctuation(Token.backQuote);
      case >= $0 && <= $9:
        readNumericToken();
      case $quot || $apostrophe:
        readString(code);
      case $slash:
        _readTokenSlash();
      case $percent || $asterisk:
        _readTokenStarOrModulo(code);
      case $pipe || $ampersand:
        _readTokenPipeOrAmpersand(code);
      case $caret:
        codeAt(pos + 1) == $equal ? _finishOp(Token.assign, 2) : _finishOp(Token.bitwiseXor, 1);
      case $plus || $minus:
        _readTokenPlusOrMinus(code);
      case $lessThan || $greaterThan:
        _readTokenLessOrGreater(code);
      case $equal || $exclamation:
        _readTokenEqualsOrExclamation(code);
      case $question:
        _readTokenQuestion();
      case $tilde:
        _finishOp(Token.prefix_, 1);
      case $hash:
        _readTokenNumberSign();
      default:
        _unexpectedCharacter(code);
    }
  }

  void _readTokenDot() {
    final next = codeAt(pos + 1);
    if (next >= $0 && next <= $9) {
      readNumber(startsWithDot: true);
    } else if (ecmaVersion >= 6 && next == $dot && codeAt(pos + 2) == $dot) {
      _finishPunctuation(Token.ellipsis, 3);
    } else {
      _finishPunctuation(Token.dot);
    }
  }

  void _readTokenSlash() {
    if (exprAllowed) {
      pos++;
      readRegexp();
    } else if (codeAt(pos + 1) == $equal) {
      _finishOp(Token.assign, 2);
    } else {
      _finishOp(Token.slash, 1);
    }
  }

  void _readTokenStarOrModulo(int code) {
    final isPower = ecmaVersion >= 7 && code == $asterisk && codeAt(pos + 1) == $asterisk;
    final size = isPower ? 2 : 1;
    if (codeAt(pos + size) == $equal) {
      _finishOp(Token.assign, size + 1);
    } else {
      _finishOp(isPower ? Token.starStar : (code == $asterisk ? Token.star : Token.modulo), size);
    }
  }

  void _readTokenPipeOrAmpersand(int code) {
    final next = codeAt(pos + 1);
    final isPipe = code == $pipe;
    if (next == code) {
      if (ecmaVersion >= 12 && codeAt(pos + 2) == $equal) {
        _finishOp(Token.assign, 3);
      } else {
        _finishOp(isPipe ? Token.logicalOr : Token.logicalAnd, 2);
      }
    } else if (next == $equal) {
      _finishOp(Token.assign, 2);
    } else {
      _finishOp(isPipe ? Token.bitwiseOr : Token.bitwiseAnd, 1);
    }
  }

  void _readTokenPlusOrMinus(int code) {
    final next = codeAt(pos + 1);
    if (next == code) {
      final isComment =
          next == $minus &&
          !inModule &&
          codeAt(pos + 2) == $greaterThan &&
          (lastTokEnd == 0 || hasLineBreak(lastTokEnd, pos));
      isComment ? _skipHtmlComment(3) : _finishOp(Token.incDec, 2);
    } else if (next == $equal) {
      _finishOp(Token.assign, 2);
    } else {
      _finishOp(Token.plusMin, 1);
    }
  }

  void _readTokenLessOrGreater(int code) {
    final next = codeAt(pos + 1);
    if (next == code) {
      final size = code == $greaterThan && codeAt(pos + 2) == $greaterThan ? 3 : 2;
      codeAt(pos + size) == $equal ? _finishOp(Token.assign, size + 1) : _finishOp(Token.bitShift, size);
    } else if (!inModule && input.startsWith('<!--', pos)) {
      _skipHtmlComment(4);
    } else {
      _finishOp(Token.relational, next == $equal ? 2 : 1);
    }
  }

  void _readTokenEqualsOrExclamation(int code) {
    final next = codeAt(pos + 1);
    if (next == $equal) {
      _finishOp(Token.equality, codeAt(pos + 2) == $equal ? 3 : 2);
    } else if (code == $equal && next == $greaterThan && ecmaVersion >= 6) {
      _finishPunctuation(Token.arrow, 2);
    } else {
      _finishOp(code == $equal ? Token.eq : Token.prefix_, 1);
    }
  }

  void _readTokenQuestion() {
    final next = codeAt(pos + 1);
    final next2 = codeAt(pos + 2);
    if (ecmaVersion >= 11 && next == $dot && next2 != endOfInput && (next2 < $0 || next2 > $9)) {
      _finishOp(Token.questionDot, 2);
    } else if (ecmaVersion >= 12 && next == $question && next2 == $equal) {
      _finishOp(Token.assign, 3);
    } else if (ecmaVersion >= 11 && next == $question) {
      _finishOp(Token.coalesce, 2);
    } else {
      _finishOp(Token.question, 1);
    }
  }

  void _readTokenNumberSign() {
    var code = $hash;
    if (ecmaVersion >= 13 && pos < input.length - 1) {
      pos++;
      code = fullCodeAt(pos);
      if (isIdentifierStart(code) || code == $backslash) {
        finishToken(Token.privateId, readWord1());
        return;
      }
    }
    _unexpectedCharacter(code);
  }

  // Words

  /// Reads an identifier or the flags of a regular expression, with its escapes resolved.
  String readWord1() {
    containsEsc = false;
    var word = '';
    var first = true;
    var chunkStart = pos;
    final astral = ecmaVersion >= 6;
    while (pos < input.length) {
      final code = fullCodeAt(pos);
      if (isIdentifierChar(code, astral: astral)) {
        pos += unitsOf(code);
      } else if (code == $backslash) {
        containsEsc = true;
        word += input.substring(chunkStart, pos);
        final escStart = pos;
        pos++;
        if (codeAt(pos) != $u) invalidStringToken(pos, r'Expecting Unicode escape sequence \uXXXX');
        pos++;
        final esc = readCodePoint();
        final isValid = first ? isIdentifierStart(esc, astral: astral) : isIdentifierChar(esc, astral: astral);
        if (!isValid) invalidStringToken(escStart, 'Invalid Unicode escape');
        word += String.fromCharCode(esc);
        chunkStart = pos;
      } else {
        break;
      }
      first = false;
    }
    return word + input.substring(chunkStart, pos);
  }

  void _readWord() {
    final word = readWord1();
    final keyword = keywords.contains(word) ? Token.ofKeyword[word] : null;
    // Escaped `in` and `instanceof` are read as names.
    final isName = keyword == null || containsEsc && (keyword == Token.in_ || keyword == Token.instanceof_);
    finishToken(isName ? Token.name_ : keyword, word);
  }
}
