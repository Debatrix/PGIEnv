#!/usr/bin/env python3
"""Verify EQA question generators against a live AI2-THOR episode.

Runs a short real episode so ``ThorTracker`` accumulates per-timestep state,
then invokes the selected question generators, checks every generated question
against well-formedness assertions, and prints/saves the results. Use this to
test a new generator (see ``.claude/skills/eqa-generator/``) or to inspect the
questions a scene yields.

Usage:
    # verify generators on the shipped smoke_test task
    python scripts/verify_eqa_generator.py \
        --eval-set smoke_test \
        --generators obj_loc_current,obj_loc_initial \
        --num-questions 3 --x-display 2

    # exercise every registered generator (default when --generators omitted)
    python scripts/verify_eqa_generator.py --eval-set examples --x-display 1

    # list all registered generator ids
    python scripts/verify_eqa_generator.py --list
"""

import os
import re
import sys
import json
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pgibench.envs.pgi_alfred.PGIAlfEnv import PGIAlfEnv

# Safe filler actions used to accumulate tracker timesteps before generation.
FILLER_ACTIONS = ['rotate right', 'look up', 'move ahead', 'rotate left',
                  'look down']

# Malformation patterns that must never reach a generated question.
DUP_WORD = re.compile(r'\b(\w+)\s+\1\b', re.IGNORECASE)
ONE_STEPS = re.compile(r'\b1 steps\b', re.IGNORECASE)


def check_question(question):
    """Return a list of well-formedness violations for one question."""
    issues = []
    texts = [str(question['question_text'])] + [
        str(v) for v in question['options'].values()]
    for text in texts:
        m = DUP_WORD.search(text)
        if m:
            issues.append(f'duplicated word {m.group(0)!r} in {text!r}')
        if ONE_STEPS.search(text):
            issues.append(f'"1 steps" pluralization bug in {text!r}')
    option_texts = [str(v) for v in question['options'].values()]
    if len(option_texts) != len(set(option_texts)):
        issues.append(f'duplicate option texts: {option_texts}')
    evidence = question.get('evidence') or {}
    options_info = evidence.get('options_info')
    if options_info:
        from_evidence = sorted(
            label for label, info in options_info.items()
            if info.get('is_correct'))
        answers = sorted(a.strip() for a in
                         str(question['correct_answer']).split(','))
        if answers != from_evidence:
            issues.append(f'answer key {answers} contradicts evidence '
                          f'{from_evidence}')
    return issues


def main():
    parser = argparse.ArgumentParser(
        description='Run EQA generators on a live AI2-THOR episode.')
    parser.add_argument('--eval-set', type=str, default='smoke_test',
                        help='Eval set under pgibench/envs/pgi_alfred/data/tasks/.')
    parser.add_argument('--selected-index', type=int, default=0,
                        help='Task index within the eval set (0-based).')
    parser.add_argument('--generators', type=str, default='',
                        help='Comma-separated generator ids to exercise '
                             '(default: every registered generator).')
    parser.add_argument('--num-questions', type=int, default=3,
                        help='Questions to sample per generator.')
    parser.add_argument('--batch', type=int, default=0,
                        help='Also draw one random batch of N questions and '
                             'assert the batch has no duplicate texts.')
    parser.add_argument('--steps', type=int, default=5,
                        help='Filler actions to execute before generating.')
    parser.add_argument('--x-display', type=str, default='1',
                        help='X display number running Xvfb/Xorg.')
    parser.add_argument('--out', type=str,
                        default='running/verify_eqa/questions.json',
                        help='Where to save the generated questions.')
    parser.add_argument('--list', action='store_true',
                        help='List registered generator ids and exit.')
    args = parser.parse_args()

    env = PGIAlfEnv(
        eval_set=args.eval_set,
        down_sample_ratio=1.0,
        exp_name='verify_eqa',
        selected_indexes=[args.selected_index],
        detection_box=False,
        resolution=500,
        action_display_mode='command',
        enable_eqa=True,
        x_display=args.x_display,
    )
    env.reset()

    if args.list:
        for gen_id in sorted(env.eqa_generator.get_registered_generators()):
            print(gen_id)
        env.close()
        return

    selected = [g.strip() for g in args.generators.split(',') if g.strip()]
    if not selected:
        selected = sorted(env.eqa_generator.get_registered_generators())
    registered = env.eqa_generator.get_registered_generators()
    unknown = [g for g in selected if g not in registered]
    if unknown:
        print(f'Unknown generators: {unknown}')
        print('Registered generators:')
        for gen_id in sorted(registered):
            print(f'  - {gen_id}')
        env.close()
        sys.exit(1)

    # Accumulate tracker timesteps with safe filler actions (failures are fine;
    # the tracker records the state either way). Keep stepping even after the
    # env reports done — generators need timesteps, not a finished task.
    for i in range(args.steps):
        cmd = FILLER_ACTIONS[i % len(FILLER_ACTIONS)]
        try:
            _obs, _reward, done, info = env.step(cmd)
        except Exception as e:
            print(f'step {i + 1}: {cmd} -> env refused further steps ({e})')
            break
        print(f'step {i + 1}: {cmd} -> '
              f'success={info["last_action_success"]}, '
              f'feedback={info["env_feedback"][:60]}')

    generated, failed = [], 0
    for gen_id in selected:
        for _ in range(args.num_questions):
            question = env.eqa_generator.generate_specific_question(
                question_id=gen_id, timestep=None, seed=None)
            if question:
                generated.append(question)
            else:
                failed += 1
                print(f'[{gen_id}] generator returned None '
                      f'(insufficient tracker data for this scene?)')

    violations = []
    for question in generated:
        violations.extend(f"[{question['metadata']['question_id']}] {issue}"
                          for issue in check_question(question))

    if args.batch:
        batch = env.eqa_generator.generate_batch_questions(
            num_questions=args.batch, seed=0)
        batch_issues = []
        seen = set()
        for question in batch:
            if question['question_text'] in seen:
                batch_issues.append(
                    f"duplicate batch text: {question['question_text']!r}")
            seen.add(question['question_text'])
            batch_issues.extend(check_question(question))
        print(f'\nbatch draw: {len(batch)} questions, '
              f'{len(batch_issues)} issue(s)')
        violations.extend(f'[batch] {issue}' for issue in batch_issues)

    print(f'\nGenerated {len(generated)} question(s), {failed} failed '
          f'across {len(selected)} generator(s), '
          f'{env._current_step} tracker timesteps.')

    if violations:
        print(f'\nASSERTIONS FAILED ({len(violations)}):')
        for issue in violations:
            print(f'  - {issue}')
        env.close()
        sys.exit(1)
    print('All well-formedness assertions passed.')

    for i, q in enumerate(generated):
        print(f'\n--- question {i + 1} ---')
        print(json.dumps(q, indent=2, ensure_ascii=False))

    if generated:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(generated, f, indent=2, ensure_ascii=False)
        print(f'\nSaved to {args.out}')

    env.close()


if __name__ == '__main__':
    main()
