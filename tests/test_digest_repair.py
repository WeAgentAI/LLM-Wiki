import sys
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm_wiki_bench"))
import bench_ingest as ingest


class DigestRepairTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        wiki = Path(tmp.name)
        article = wiki / "sources/articles/sample.md"
        self.digest = wiki / "sources/digests/sample.md"
        for path in (article, self.digest):
            path.parent.mkdir(parents=True)
        article.write_text("# Sample\nA source fact.\n", encoding="utf-8")
        self.frontmatter = "---\nsource_article: sample\n\n---\n"
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(ingest.config, "WIKI_DIR", wiki))
        patches.enter_context(redirect_stdout(StringIO()))
        self.model = patches.enter_context(patch.object(ingest, "call_llm"))
        self.mark = patches.enter_context(patch.object(ingest.error_book, "mark_samples_fixed"))

    def write_digest(self, context, facts="- A fact."):
        text = (
            self.frontmatter + "# Sample\n\n## Summary\nA summary.\n\n"
            f"## Key Facts\n{facts}\n\n## Key Entities\n- An entity.\n\n"
            f"## Related Context\n{context}\n\n## Notes\nKeep this section.\n"
        )
        self.digest.write_text(text, encoding="utf-8")
        return text

    def test_replaces_placeholders_and_skips_repaired_digest(self):
        replacement = r"- See docs\manual for context."
        for placeholder in ("(to be filled)", "- (to be filled)", ""):
            with self.subTest(placeholder=placeholder):
                original = self.write_digest(placeholder)
                self.model.reset_mock(return_value=True)
                self.mark.reset_mock()
                self.model.return_value = "## Related Context\n" + replacement

                self.assertEqual(ingest.llm_fix_incomplete_digests(), 1)
                expected = original.replace(
                    f"## Related Context\n{placeholder}\n\n",
                    f"## Related Context\n{replacement}\n\n",
                )
                self.assertEqual(self.digest.read_text(encoding="utf-8"), expected)
                repaired = self.digest.read_bytes()
                self.assertEqual(ingest.llm_fix_incomplete_digests(), 0)
                self.assertEqual(self.digest.read_bytes(), repaired)
                self.model.assert_called_once()
                self.mark.assert_called_once_with("digest_incomplete", ["sources/digests/sample.md"])

    def test_placeholder_response_leaves_file_and_error_book_unmodified(self):
        self.write_digest("- (to be filled)")
        original = self.digest.read_bytes()
        self.model.return_value = "## Related Context\n- (to be filled)"

        self.assertEqual(ingest.llm_fix_incomplete_digests(), 0)
        self.assertEqual(self.digest.read_bytes(), original)
        self.mark.assert_not_called()

    def test_partial_repair_keeps_digest_incomplete(self):
        self.write_digest("- (to be filled)", facts="- (to be filled)")
        self.model.return_value = "## Related Context\n- Recovered context."

        self.assertEqual(ingest.llm_fix_incomplete_digests(), 0)
        self.assertIn("- Recovered context.", self.digest.read_text(encoding="utf-8"))
        self.mark.assert_not_called()


if __name__ == "__main__":
    unittest.main()
