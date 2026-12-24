"""Derived text belongs only in the proposal search. The input remains original."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from edit_proposals import candidate, search_source
from reuse import CopySource


class EditProposals(unittest.TestCase):
    def test_general_quoted_substitution_and_identifier_boundaries(self):
        request = (
            "Rename the receiver `connection` to `peer`.\n\n```swift\n"
            "func send(connection: Int) {\n   let connections = [connection]\n}\n```"
        )
        self.assertEqual(
            candidate(request), "func send(peer: Int) {\n   let connections = [peer]\n}"
        )
        request = '~~~js\nconst f = v => v ?? \'n/a\';\n~~~\nReplace "n/a" with "offline".'
        self.assertEqual(candidate(request), "const f = v => v ?? 'offline';")

    def test_literal_and_keyword_changes_never_expand_regular_expression_groups(self):
        self.assertEqual(
            candidate("Swap `4+?` with `\\1`.\n```txt\n4+? test 4+?\n```"), "\\1 test \\1"
        )
        self.assertEqual(candidate("Change '  ' to ' '.\n~~~\nx  y\n~~~"), "x y")
        self.assertEqual(
            candidate("Replace `extra` with ``.\n```\nlet x = extra + n\n```"), "let x =  + n"
        )

    def test_ignore_ambiguous_or_unbounded_text(self):
        for text in [
            "What does `a` mean here?\n```cc\nint a;\n```",
            "Replace `a` with `b`.\n```\nint a;\n```\n```\nvoid a();\n```",
            "Replace `a` with `b`.\n```\nint a;",
            "Rename `p` to `q`.\n```c\nint ptr;\n```",
            "Replace `a` with `<|eot|>`.\n```\nint a;\n```",
            "Replace `abb` with `" + ("z" * 120) + "`.\n```\n" + ("abb " * 19000) + "\n```",
            "Replace `x` with `q`.\n```\n" + ("x " * 60000) + "\n```",
            "What does this comment do?\n```c\n// Rename `x` to `y`\nint x;\n```",
        ]:
            self.assertIsNone(candidate(text))

    def test_unambiguous_whole_line_proposals_keep_indentation_and_blank_lines(self):
        src = "start\n    x = obtain()\n    debug(x)\n\n    return x"
        request = "\n~~~\n" + src + "\n~~~"
        self.assertEqual(
            candidate("Remove the line containing 'debug('." + request),
            "start\n    x = obtain()\n\n    return x",
        )
        self.assertEqual(
            candidate("Insert `    audit(x)` before `    debug(x)`." + request),
            src.replace("    debug(x)", "    audit(x)\n    debug(x)"),
        )
        self.assertEqual(
            candidate('Add "    guard(x)" on the line after "x = obtain()".' + request),
            src.replace("    debug(x)", "    guard(x)\n    debug(x)"),
        )
        self.assertIsNone(candidate("Delete the line containing 'x'." + request))
        self.assertIsNone(candidate("Delete the line containing ''." + request))
        self.assertIsNone(candidate("Add `    next()` before `x`." + request))
        self.assertIsNone(candidate("Just mention 'x' after 'y'." + request))

    def test_alternative_source_is_never_written_to_the_real_prompt(self):
        seen = list(range(80))
        original = seen.copy()
        extra = seen[22:40] + [800, 801, 802]
        search = search_source(seen, extra)
        self.assertEqual(seen, original)
        self.assertIs(search_source(seen, []), seen)
        proposal = CopySource(search, 6)
        proposal.accept(seen[24:40])
        self.assertEqual(proposal.continuation(3), [800, 801, 802])
        # After the target rejects the proposed tokens, we can return to the
        # original input. No generated tokens are added until acceptance.
        self.assertEqual(proposal.output, seen[24:40])
        proposal.accept(seen[40:52])
        self.assertEqual(proposal.continuation(4), seen[52:56])
