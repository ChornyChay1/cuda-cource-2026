"""Publish an infrastructure error when static preparation cannot finish."""

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

Api = Callable[[str, dict[str, str] | None], Any]
Snapshot = tuple[str, str]


def snapshot(repository: str, number: int, branch: str, pull: dict[str, Any]) -> Snapshot | None:
    if pull.get('number') != number or pull.get('state') != 'open':
        return None
    base = pull['base']
    if base['ref'] != branch or base['repo']['full_name'] != repository:
        return None
    sha = pull['head']['sha']
    if not re.fullmatch(r'[0-9a-f]{40}', sha) or sha == '0' * 40:
        raise ValueError('Invalid PR head SHA')
    # Match the checked inputs in the pinned runner's context_fingerprint.
    fields = {
        'repository': repository, 'number': number, 'author': pull['user']['login'],
        'head_sha': sha, 'base_sha': base['sha'], 'base_ref': branch, 'default_branch': branch,
        'title': pull['title'], 'body': '' if pull['body'] is None else pull['body'],
    }
    canonical = json.dumps(fields, ensure_ascii=True, sort_keys=True, separators=(',', ':'))
    return sha, hashlib.sha256(canonical.encode()).hexdigest()


def latest_status(api: Api, sha: str, context: str) -> tuple[bool, dict[str, Any] | None]:
    statuses = api(f'/commits/{sha}/statuses?per_page=100&page=1', None)
    if (not isinstance(statuses, list) or len(statuses) > 100
            or any(not isinstance(status, dict) for status in statuses)):
        raise ValueError('Invalid status history')
    for status in statuses:
        if status.get('context') == context:
            return True, cast(dict[str, Any], status)
    # A full page without the context does not prove that the status is absent.
    return len(statuses) < 100, None


def report_failure(api: Api, repository: str, number: int, branch: str,
                   expected: Snapshot | None, url: str) -> bool:
    if expected is None:
        return False
    sha, fingerprint = expected
    if not re.fullmatch(r'[0-9a-f]{40}', sha) or not re.fullmatch(r'[0-9a-f]{64}', fingerprint):
        raise ValueError('Invalid preparation identity')

    def unchanged() -> bool:
        return (api('', None)['default_branch'] == branch
                and snapshot(repository, number, branch, api(f'/pulls/{number}', None)) == expected)

    if not unchanged():
        return False
    context = f'submission/static/pr-{number}'
    known, latest = latest_status(api, sha, context)
    if not known:
        return False
    if latest is not None:
        creator = latest.get('creator')
        if (latest.get('state') != 'pending' or latest.get('target_url') != url
                or not isinstance(creator, dict) or creator.get('type') != 'Bot'
                or creator.get('login') != 'github-actions[bot]'):
            return False
    # Preserve other runs' results. GitHub has no conditional status write.
    if not unchanged() or latest_status(api, sha, context) != (True, latest):
        return False
    api(f'/statuses/{sha}', {
        'context': context, 'state': 'error', 'target_url': url,
        'description': 'Инфраструктурная ошибка CI: не удалось подготовить проверку.',
    })
    return True


def main() -> None:
    repository = os.environ['GITHUB_REPOSITORY']
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', repository, re.ASCII) or {'.', '..'} & set(repository.split('/')):
        raise ValueError('Invalid GitHub repository')
    number, run, attempt = (int(os.environ[key]) for key in ('PR_NUMBER', 'GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT'))
    if min(number, run, attempt) <= 0:
        raise ValueError('Invalid PR or run identifier')
    event = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_bytes())
    branch = event['repository']['default_branch']
    name = os.environ['GITHUB_EVENT_NAME']
    if name == 'pull_request_target':
        expected = snapshot(repository, number, branch, event['pull_request'])
    elif name == 'issue_comment':
        # The report job already requires admission from the pinned runner for comments.
        sha, fingerprint = os.environ.get('PREPARED_HEAD', ''), os.environ.get('PREPARED_FINGERPRINT', '')
        expected = (sha, fingerprint) if sha and fingerprint else None
    else:
        return

    def api(path: str, payload: dict[str, str] | None) -> Any:
        args = ['gh', 'api', '--hostname', 'github.com', f'repos/{repository}{path}']
        if payload is not None:
            args += ['--method', 'POST', '--input', '-']
        body = json.dumps(payload) if payload is not None else ''
        response = subprocess.run(args, input=body, text=True, stdout=subprocess.PIPE, check=True, timeout=15)
        return json.loads(response.stdout)

    url = f'https://github.com/{repository}/actions/runs/{run}/attempts/{attempt}'
    if report_failure(api, repository, number, branch, expected, url):
        print('Статус инфраструктурной ошибки опубликован.')
    else:
        print('Статус PR не изменён.')


if __name__ == '__main__':
    main()
