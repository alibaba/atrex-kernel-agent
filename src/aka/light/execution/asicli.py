"""Private Pod access for the shared AKA remote transport interface."""
import argparse
import json
import os
import subprocess
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    boundary = args.index('--') if '--' in args else len(args)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('identity', 'exec'))
    parser.add_argument('--pod', required=True)
    for key in ('context', 'namespace', 'uid', 'container'):
        parser.add_argument('--' + key)
    config = parser.parse_args(args[:boundary])
    command = args[boundary + 1:]
    for value in (config.pod, config.context, config.namespace, config.uid, config.container):
        if value and value.startswith('-'):
            parser.error('invalid target identifier')
    cli = ['asicli', '--no-update-check', 'console']
    flags = ['-p', config.pod]
    for flag, value in [('--cluster', config.context), ('--namespace', config.namespace)]:
        if value:
            flags.extend([flag, value])
    if config.operation == 'exec':
        if not command:
            parser.error('exec requires -- COMMAND')
        if config.container:
            flags.extend(['--container', config.container])
        if config.uid:
            flags.extend(['--uid', config.uid])
        return os.execvp(cli[0], [*cli, 'exec', *flags, '--', *command])
    if command:
        parser.error('identity accepts no command')
    proc = subprocess.run([*cli, 'podinfo', *flags, '-o', 'json'], capture_output=True)
    if proc.returncode:
        # The host retry classifier reads these transient diagnostics in memory.
        sys.stderr.buffer.write(proc.stderr)
        return proc.returncode
    pod = json.loads(proc.stdout)
    pod = pod.get('Pod', pod)
    if isinstance(pod, str):
        pod = json.loads(pod)
    uid = pod['metadata']['uid']
    if config.uid and uid != config.uid:
        parser.exit(1, 'Pod UID mismatch\n')
    statuses = [{k: v for k, v in status.items()
                 if k in {'name', 'containerID', 'imageID', 'restartCount'}} |
                {'state': {'running': {'startedAt': status['state']['running']['startedAt']}}
                 if status.get('state', {}).get('running', {}).get('startedAt') else {}}
                for status in pod['status']['containerStatuses']]
    print(json.dumps({'metadata': {'uid': uid}, 'status': {'containerStatuses': statuses}}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
