from pathlib import Path

import pytest
import torch

from scripts.ib_local.gdn_process import OBJECT_ID, initial_closure, lower, primitive_registry
from scripts.ib_local.lifecore_exec import Apply, Primitive, Value, eval_term, value_from_dict
from scripts.ib_local.lifecore_language import LanguageError, compile_form, parse
from scripts.ib_local.lifecore_language_runtime import LanguageSession


EXAMPLES = Path(__file__).resolve().parents[1] / "docs/information_boltzmann/examples"


def execute(session, source, *, commit=True):
    term, = parse(source)
    return session.execute(compile_form(term), commit=commit)


def load_example(session, name):
    for form in parse((EXAMPLES / name).read_text(encoding="utf-8")):
        assert session.execute(compile_form(form))["status"] == "published"


def test_real_source_and_generated_code_use_the_same_evaluator():
    with LanguageSession(":memory:") as session:
        assert execute(session, '(run (compile (quasiquote (+ (unquote (* 2 3)) 4))))') == {
            "status": "ok", "value": 10,
        }
        assert execute(session, '(run (compile (quasiquote (+ (splice (list 4 6))))))')["value"] == 10
        assert execute(session, '(let length (fn (x) (+ x 1)) (length 9))')["value"] == 10
        assert execute(session, """
          (let code (compile (quote (+ free 2)))
            (let edited (substitute code "free" (literal 8))
              (list (length (get (fields edited) "args")) (run edited))))
        """)["value"] == [2, 10]
        assert execute(session, '(fold (fn (p) (+ (first p) (second p))) 0 (list 1 2 3) 3)')["value"] == 6
        with pytest.raises(LanguageError, match="unbound"):
            execute(session, "(run (compile (quote (+ unknown 1))))")
        execute(session, '(define "measure" (fn (x) (+ x 1)))')
        edit = '(replace (version "measure" 1) (fn (x) (+ x 2)))'
        assert execute(session, edit, commit=False)["value"]["__edit__"]
        compare = '(let both (stage ' + edit + ') (list ((first both) 1) ((second both) 1)))'
        assert execute(session, compare)["value"] == [2, 3]
        assert execute(session, '((head "measure") 1)')["value"] == 2
        assert execute(session, edit)["version"] == 2
        assert execute(session, '((version "measure" 1) 1)')["value"] == 2
        assert execute(session, '((head "measure") 1)')["value"] == 3
        with pytest.raises(LanguageError, match="stale edit"):
            execute(session, edit)


def test_loaded_editor_rewrites_itself_and_then_edits_another_program(tmp_path):
    state = tmp_path / "life.sqlite"
    with LanguageSession(state) as session:
        load_example(session, "reflective_revision.life")
        source = '((head "learn") (record "route" "ask" "question" "Where can I check this?"))'
        assert "ticket" not in execute(session, source, commit=False)
        pending = execute(session, source)
        assert pending["port"] == "reading"
    evidence = {
        "target": "learn", "mode": "use-input", "field": "route", "key": "have-evidence",
        "payload-field": "evidence",
    }
    with LanguageSession(state) as session:
        with pytest.raises(LanguageError, match="port does not match"):
            session.receive(pending["ticket"], "reading:1", "other", evidence)
        first = session.receive(pending["ticket"], "reading:1", "reading", evidence)
        assert first == {"status": "published", "name": "learn", "version": 2, "previous": 1}
        assert session.receive(pending["ticket"], "reading:1", "reading", evidence) == first
        with pytest.raises(LanguageError, match="different evidence"):
            session.receive(pending["ticket"], "reading:2", "reading", evidence)
        assert len(session.history("learn")) == 2
        assert session.history("learn")[-1]["origin"]["receipts"][0]["event"] == "reading:1"
    with LanguageSession(state) as session:
        settled = execute(session, """
            ((head "learn") (record "route" "have-evidence" "evidence"
              (record "target" "describe" "mode" "literal" "field" "object"
                      "key" "umbrella" "value" "keeps off rain")))
        """)
        assert settled["name"] == "describe" and settled["version"] == 2
        old_source = '((version "learn" 1) (record "route" "have-evidence"))'
        assert execute(session, old_source, commit=False)["status"] == "awaiting_external"
        assert execute(session, '((head "describe") (record "object" "umbrella"))')["value"] == "keeps off rain"
        assert execute(session, '((head "describe") (record "object" "book"))')["value"] == "undetermined"
        assert ["learn", 2] in session.history("describe")[-1]["origin"]["definitions"]
        assert execute(session, """
          (let history (origin (head "learn"))
            (let received (get (get history "receipts") 0)
              (let original (evidence (get received "event"))
                (list (kind (get history "term")) (get (get original "payload") "target")))))
        """)["value"] == ["Apply", "learn"]


def test_dynamic_requests_at_one_call_site_suspend_independently(tmp_path):
    state = tmp_path / "loop.sqlite"
    with LanguageSession(state) as session:
        first = execute(session, """
            (fold (fn (p) (+ (first p) (request "number" (second p)))) 0 (list "a" "b") 2)
        """)
        assert first["payload"] == "a"
    with LanguageSession(state) as session:
        second = session.receive(first["ticket"], "number:a", "number", 4)
        assert second["payload"] == "b" and first["ticket"] != second["ticket"]
    with LanguageSession(state) as session:
        assert session.receive(second["ticket"], "number:b", "number", 9) == {"status": "ok", "value": 13}


def test_pinned_function_and_literal_receipt_survive_pause_and_reopen(tmp_path):
    state = tmp_path / "pinned.sqlite"
    with LanguageSession(state) as session:
        execute(session, '(define "consumer" (fn (x) (pair "first" x)))')
        wait = execute(session, '((head "consumer") (request "source" "read"))')
        execute(session, '(replace (head "consumer") (fn (x) (pair "second" x)))')
    data = {"__closure__": True, "param": "external document", "nested": {"__record__": "plain text"}}
    with LanguageSession(state) as session:
        done = session.receive(wait["ticket"], "source:1", "source", data)
        assert value_from_dict(done["value"]) == ("first", data)
        assert value_from_dict(execute(session, '((head "consumer") 1)')["value"]) == ("second", 1)


def test_source_authors_a_real_gdn_transition_and_can_rewrite_it():
    contact = (
        torch.tensor([[[[0.1, 0.2], [0.3, 0.4]]]]),
        (torch.tensor([[[[0.8]]]]), (torch.tensor([[[[0.2]]]]),
            (torch.tensor([[[[0.5], [0.6]]]]), (torch.tensor([[[[0.4], [0.3]]]]),
                (torch.tensor([[[[0.2], [0.1]]]]), torch.tensor(0.0)))))),
    )
    def native(value):
        return eval_term(Apply(Value(initial_closure()), Value(value)), primitives=primitive_registry()).outcome

    legacy = native(contact)
    with LanguageSession(":memory:") as session:
        load_example(session, "gdn_association.life")
        def apply(version=None):
            if version is None:
                ref = Primitive("head", (Value("association"),))
            else:
                ref = Primitive("version", (Value("association"), Value(version)))
            return value_from_dict(session.execute(Apply(ref, Value(contact)))["value"])

        observed = apply()
        torch.testing.assert_close(observed[0], legacy[0], atol=0, rtol=0)
        torch.testing.assert_close(observed[1], legacy[1], atol=0, rtol=0)
        execute(session, """
          (define "rewrite-at"
            (fn (ref path transform)
              (let old (read ref)
                (let source (body old)
                  (replace ref
                    (with-body old (replace-node source path (transform (node-at source path)))))))))
        """)
        published = execute(session, """
          ((head "rewrite-at") (head "association") (list "next_term" "next_term" "first_term")
            (fn (old)
              (let factor (compile (quote (* 0.5 null)))
                (replace-node factor (list "args" 1) old))))
        """)
        assert published["version"] == 2
        state, (decay, (rate, tail)) = contact
        expected = native((state, (decay, (rate * 0.5, tail))))
        torch.testing.assert_close(apply(), expected, atol=0, rtol=0)
        torch.testing.assert_close(apply(version=1), legacy, atol=0, rtol=0)

        # Hand the language the exact definition used by the body. A source
        # program produces an edit that the existing native lowering accepts.
        session.execute(Primitive("define", (Value(OBJECT_ID), Value(initial_closure()))))
        native_edit = execute(session, """
          (let ref (head "lifecore:body:gdn:terminal-association")
            (let old (read ref)
              (let new-prediction
                (compile (quote (fn (bindings)
                  (* 0.5 (* (second (first bindings))
                    (prim "gdn_read" (first (first bindings)) (second bindings)))))))
                (replace ref (with-body old (substitute (body old) "prediction" new-prediction))))))
        """)
        assert native_edit["version"] == 2
        current = execute(session, '(read (head "lifecore:body:gdn:terminal-association"))')
        assert lower(value_from_dict(current["value"])) == 0.5
