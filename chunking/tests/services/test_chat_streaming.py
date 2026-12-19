import asyncio
import unittest
from unittest import mock

from app.bot import streaming
from app.bot.nodes import parse_display_images
from app.bot.streaming import DisplayCommandFilter


def _run_filter(deltas):
    f = DisplayCommandFilter()
    out = "".join(f.feed(d) for d in deltas)
    return out + f.finish()


class DisplayCommandFilterTest(unittest.TestCase):
    def test_plain_text_passes_through(self):
        self.assertEqual(_run_filter(["Xin ", "chào ", "bạn."]), "Xin chào bạn.")

    def test_command_split_across_deltas_is_removed(self):
        deltas = ["Đây là ảnh. ", "[DISP", "LAY_IMA", "GES: IMG_1, ", "IMG_2]"]
        self.assertEqual(_run_filter(deltas), "Đây là ảnh. ")

    def test_text_after_command_is_kept(self):
        self.assertEqual(_run_filter(["A [display_images: 3] B"]), "A  B")

    def test_bracket_that_is_not_the_command_is_released(self):
        self.assertEqual(_run_filter(["Mục [", "1] và [D", "ự án]"]), "Mục [1] và [Dự án]")

    def test_unfinished_command_is_dropped_at_end(self):
        self.assertEqual(_run_filter(["Hết. [DISPLAY_IMAGES: IMG_"]), "Hết. ")

    def test_matches_non_streaming_parse(self):
        full = "Trả lời ngắn.\n[DISPLAY_IMAGES: img 4, none]"
        text, ids = parse_display_images(full)
        self.assertEqual(ids, ["IMG_4"])
        self.assertEqual(_run_filter([full[:9], full[9:20], full[20:]]).strip(), text)


class StreamChatGraphTest(unittest.TestCase):
    def _collect(self, decision, llm_deltas):
        async def fake_route(state):
            return {"route_decision": decision}

        async def fake_retrieve(state):
            return {"context": "ngữ cảnh", "retrieval_result": None}

        async def fake_stream(prompt):
            self.prompts.append(prompt)
            for d in llm_deltas:
                yield d

        self.prompts = []
        inputs = {"question": "Hỏi?", "history": [], "system_prompt": "SYS", "collections": ["c"]}
        with mock.patch.object(streaming, "route_question", fake_route), \
             mock.patch.object(streaming, "retrieve_text_node", fake_retrieve), \
             mock.patch.object(streaming, "retrieve_image_node", fake_retrieve), \
             mock.patch.object(streaming, "stream_llm_response_async", fake_stream):

            async def run():
                return [e async for e in streaming.stream_chat_graph(inputs)]

            return asyncio.run(run())

    def test_rag_streams_deltas_then_final_state(self):
        events = self._collect("rag", ["Câu ", "trả lời. ", "[DISPLAY_IMAGES: IMG_2]"])
        deltas = "".join(e["delta"] for e in events if "delta" in e)
        final = events[-1]["final_state"]
        self.assertEqual(deltas.strip(), "Câu trả lời.")
        self.assertEqual(final["generation"], "Câu trả lời.")
        self.assertEqual(final["selected_image_ids"], ["IMG_2"])
        self.assertIn("ngữ cảnh", self.prompts[0])  # RAG prompt carries the retrieved context

    def test_general_route_skips_retrieval_and_filter(self):
        events = self._collect("general", ["Chào ", "bạn"])
        self.assertEqual(events[-1]["final_state"]["generation"], "Chào bạn")
        self.assertNotIn("ngữ cảnh", self.prompts[0])


if __name__ == "__main__":
    unittest.main()
