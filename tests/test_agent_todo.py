"""State, completion and concurrency contracts for the local agent task list."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import agent_todo as todo


def plan():
    return dict(schema=1, objective='Finish the authorized research work', steps=[
        dict(id='one', text='Implement', status='in_progress'),
        dict(id='two', text='Verify and publish', status='pending')])


def test_roundtrip_retains_cursor_and_rejects_false_completion(tmp_path):
    state=plan();state.update(summary='Mechanism implemented',next_action='Run the real-state verification')
    path=tmp_path/'state.json';todo.save(path,state)
    restored=todo.load(path)
    assert restored['next_action']=='Run the real-state verification'
    assert todo.next_step(restored)['id']=='one'
    assert todo.main(['--state',str(path),'check'])==2
    with pytest.raises(SystemExit):todo.main(['--state',str(path),'finish'])
    assert 'finished_at' not in todo.load(path)


def test_completed_task_requires_evidence_and_failed_update_preserves_file(tmp_path):
    path=tmp_path/'state.json';todo.save(path,plan());before=path.read_bytes()
    with pytest.raises(SystemExit):todo.main(['--state',str(path),'update','one','completed'])
    assert path.read_bytes()==before
    assert todo.main(['--state',str(path),'update','one','completed','--evidence','implementation.py'])==0
    assert todo.next_step(todo.load(path))['id']=='two'


def test_single_active_task_completion_and_reopening(tmp_path):
    path=tmp_path/'state.json';todo.save(path,plan())
    todo.main(['--state',str(path),'update','two','in_progress'])
    assert [s['status'] for s in todo.load(path)['steps']]==['pending','in_progress']
    for key in ('one','two'):
        todo.main(['--state',str(path),'update',key,'completed','--evidence','Verified actual result'])
    todo.main(['--state',str(path),'finish'])
    assert todo.load(path)['finished_at']
    todo.main(['--state',str(path),'add','three','Apply the new finding'])
    assert 'finished_at' not in todo.load(path)
    assert todo.next_step(todo.load(path))['id']=='three'


def test_process_lock_releases_and_atomic_file_remains_readable(tmp_path):
    path=tmp_path/'state.json';todo.save(path,plan())
    script=Path(todo.__file__).resolve()
    with todo.state_lock(path):
        other=subprocess.run([sys.executable,str(script),'--state',str(path),'checkpoint',
            '--summary','Concurrent update','--next-action','Continue'],capture_output=True,text=True)
        assert other.returncode==2
        assert todo.load(path)['objective']==plan()['objective']
    assert todo.main(['--state',str(path),'checkpoint','--summary','Lock released','--next-action','Continue'])==0
    assert json.loads(path.read_text(encoding='utf-8'))['summary']=='Lock released'
    assert list(tmp_path.glob('*.tmp'))==[]
