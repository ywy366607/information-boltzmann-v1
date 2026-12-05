"""Persistent agent task list. Uses only Python's standard library."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

STATUSES = ('pending', 'in_progress', 'completed', 'blocked')


@contextmanager
def state_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a+b') as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def validate(state: dict):
    if state.get('schema') != 1 or not state.get('objective'):
        raise ValueError('schema=1 and a concrete objective are required')
    steps = state.get('steps')
    if not isinstance(steps, list) or not steps:
        raise ValueError('at least one task is required')
    ids = []
    active = 0
    for step in steps:
        if not step.get('id') or not step.get('text') or step.get('status') not in STATUSES:
            raise ValueError('each task requires id, text and a supported status')
        ids.append(str(step['id']))
        active += step['status'] == 'in_progress'
        if step['status'] == 'completed' and not step.get('evidence'):
            raise ValueError('completed tasks require a result or evidence')
        if step['status'] == 'blocked' and not step.get('note'):
            raise ValueError('blocked tasks require the concrete blocker')
    if len(ids) != len(set(ids)) or active > 1:
        raise ValueError('task IDs must be unique and at most one task can be in progress')
    if state.get('finished_at') and any(s['status'] != 'completed' for s in steps):
        raise ValueError('unfinished tasks must remain active')


def load(path: Path):
    state = json.loads(path.read_text(encoding='utf-8-sig'))
    validate(state)
    return state


def save(path: Path, state: dict):
    validate(state)
    state['updated_at'] = datetime.now(timezone.utc).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix=path.name + '.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(state, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def next_step(state: dict):
    for status in ('in_progress', 'pending', 'blocked'):
        for step in state['steps']:
            if step['status'] == status:
                return step
    return None


def show(state: dict):
    print(state['objective'])
    marks = dict(pending=' ', in_progress='>', completed='x', blocked='!')
    for step in state['steps']:
        print(f"[{marks[step['status']]}] {step['id']}  {step['text']}")
        if step.get('note'):
            print('    ' + step['note'])
    if state.get('summary'):
        print('接续说明  ' + state['summary'])
    if state.get('next_action'):
        print('下一动作  ' + state['next_action'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, default=Path(__file__).resolve().parents[1] / 'scratch/agent_todo/current.json')
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('init', help='create a list from a JSON state file')
    init.add_argument('input', type=Path)
    display = commands.add_parser('show', help='read the saved list')
    display.add_argument('--json', action='store_true')
    commands.add_parser('next', help='read the next unfinished task')
    commands.add_parser('check', help='return success only when every task is complete')
    commands.add_parser('finish', help='mark an actually completed list finished')
    update = commands.add_parser('update', help='update one task after an action')
    update.add_argument('id')
    update.add_argument('status', choices=STATUSES)
    update.add_argument('--evidence', action='append', default=[])
    update.add_argument('--note')
    add = commands.add_parser('add', help='append a new task')
    add.add_argument('id')
    add.add_argument('text')
    checkpoint = commands.add_parser('checkpoint', help='save current finding and the concrete next action')
    checkpoint.add_argument('--summary', required=True)
    checkpoint.add_argument('--next-action', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command in ('show', 'next', 'check'):
            state = load(args.state)
            if args.command == 'show':
                if args.json:
                    print(json.dumps(state, ensure_ascii=False, indent=2))
                else:
                    show(state)
            else:
                task = next_step(state)
                print(json.dumps(task, ensure_ascii=False) if task else '全部任务已完成')
                if args.command == 'check' and task is not None:
                    return 2
            return 0
        with state_lock(args.state):
            if args.command == 'init':
                if args.state.exists():
                    raise ValueError('a saved list already exists; update it in place')
                state = json.loads(args.input.read_text(encoding='utf-8-sig'))
            else:
                state = load(args.state)
            if args.command == 'update':
                step = next((s for s in state['steps'] if str(s['id']) == args.id), None)
                if step is None:
                    raise ValueError('task ID does not exist')
                if args.status == 'in_progress':
                    for other in state['steps']:
                        if other['status'] == 'in_progress':
                            other['status'] = 'pending'
                step['status'] = args.status
                if args.evidence:
                    step.setdefault('evidence', []).extend(args.evidence)
                if args.note is not None:
                    step['note'] = args.note
                state.pop('finished_at', None)
            elif args.command == 'add':
                state['steps'].append(dict(id=args.id, text=args.text, status='pending'))
                state.pop('finished_at', None)
            elif args.command == 'checkpoint':
                state.update(summary=args.summary, next_action=args.next_action)
            elif args.command == 'finish':
                if next_step(state) is not None:
                    raise ValueError('unfinished tasks remain; use next to continue')
                state['finished_at'] = datetime.now(timezone.utc).isoformat()
            save(args.state, state)
        print('已保存  ' + str(args.state.resolve()))
        return 0
    except (ValueError, OSError) as error:
        parser.exit(2, str(error) + '\n')


if __name__ == '__main__':
    raise SystemExit(main())
