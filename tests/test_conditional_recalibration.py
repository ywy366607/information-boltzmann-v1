from scripts.ib_local.conditional_recalibration import DocumentCondition, Window
from scripts.run_conditional_recalibration import Document


def test_window_keeps_the_target_and_halves_remaining_span():
    for size in range(1, 100):
        for target in range(size):
            window = Window(0, size - 1)
            for _ in range((size - 1).bit_length()):
                next_window = window.update(target <= window.midpoint)
                assert next_window.lo <= target <= next_window.hi
                assert 2 * (next_window.hi - next_window.lo) <= window.hi - window.lo
                window = next_window
            assert window == Window(target, target)


def test_document_selects_an_actual_passage_not_a_task_answer(tmp_path):
    data = '# Notes\n## 1. Opening\névidence\n## 2. Closing\nLast section.\n'.encode()
    path = tmp_path / 'notes.md'; path.write_bytes(data)
    doc = Document(path)
    condition = DocumentCondition(2)
    assert not condition.observe('Byte 0; section 2.', 'unsolicited')
    for i in range(10):
        command = condition.action()
        if command is None:
            break
        reply = doc.read(command.decode())
        assert condition.observe(reply, str(i))
        assert not condition.observe(reply, str(i))
    assert condition.window == Window(data.index(b'## 2.'), data.index(b'## 2.'))
