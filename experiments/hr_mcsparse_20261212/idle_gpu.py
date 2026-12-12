"""Launch one evaluation only on an idle physical NVIDIA GPU.

No CUDA context is created by this process. The worker is its own POSIX process
group. Abort only this worker if a foreign compute PID arrives or the allotted
time runs out. This is an additional guard, not a reservation service.
"""
import argparse
import csv
import datetime
import os
import signal
import socket
import subprocess
import sys
import time

BUSY = 75
INTERRUPTED = 130


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def note(*s):
    print(utcnow(),*s,flush=True)


def query(kind,fields,index=None):
    command = ['nvidia-smi','--query-'+kind+'='+fields,'--format=csv,noheader,nounits']
    if index is not None:
        command.extend(['-i',str(index)])
    text = subprocess.check_output(command,text=True,timeout=8)
    return list(csv.reader(text.strip().splitlines(),skipinitialspace=True))


def processes(index):
    return {int(row[0]) for row in query('compute-apps','pid',index) if row}


def candidates(index,model,exclude=None):
    rows = query('gpu','index,uuid,name,memory.used,utilization.gpu',index)
    if not rows:
        raise RuntimeError('No NVIDIA devices found')
    for idx,uuid,name,mem,util in rows:
        # Fail closed on an absent reading, an unsuitable model or a busy GPU.
        if (index is not None and int(idx)!=index) or int(idx)==exclude or model not in name:
            continue
        if not mem.isdigit() or not util.isdigit() or int(mem)>=512 or int(util)>5:
            continue
        if not processes(idx):
            yield (int(idx),uuid,name)


def foreign(index,group):
    for pid in processes(index):
        try:
            if os.getpgid(pid)!=group:
                return True
        except (ProcessLookupError,PermissionError):
            # An unidentified or short-lived external PID also invalidates timing.
            return True
    return False


def terminate(own):
    # start_new_session below guarantees the group belongs to this invocation.
    if own.poll() is not None:
        return
    for sig,grace in ((signal.SIGINT,5),(signal.SIGTERM,3),(signal.SIGKILL,3)):
        try:
            os.killpg(own.pid,sig)
            own.wait(timeout=grace)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue
    raise RuntimeError('Timed out stopping the evaluation')


def allowed(a):
    return a.start<=time.time()<a.end


def run(a,command):
    if a.host and socket.gethostname().split('.')[0]!=a.host:
        raise RuntimeError('Not on the designated host')
    if not allowed(a):
        note('OUTSIDE_WINDOW')
        return BUSY
    choices=list(candidates(a.gpu,a.model,a.exclude))
    if not choices:
        note('NO_IDLE_DEVICE')
        return BUSY
    idx,uuid,name=choices[0]
    for _ in range(2):
        time.sleep(2)
        if not allowed(a) or (idx,uuid,name) not in candidates(idx,a.model):
            note('DEVICE_CHANGED',idx)
            return BUSY
    note('IDLE_CONFIRMED',idx,uuid,name)
    if not command:
        return 0
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(idx),CUDA_DEVICE_ORDER='PCI_BUS_ID',
             MC_REQUIRE_IDLE='1',MC_GPU_UUID=uuid)
    if not allowed(a):
        return BUSY
    own=subprocess.Popen(command,start_new_session=True,env=env)
    try:
        while True:
            if not allowed(a):
                note('STOP_WINDOW_END',idx)
                return BUSY
            try:
                rc=own.wait(timeout=1.5)
                break
            except subprocess.TimeoutExpired:
                if foreign(idx,own.pid):
                    note('STOP_NEW_OCCUPANT',idx)
                    return BUSY
        if rc:
            note('WORKER_EXIT',rc)
            return rc if rc>=0 else 128-rc
        if processes(idx):
            note('NOT_IDLE_ON_RETURN',idx)
            return BUSY
        note('RELEASED',idx)
        return 0
    finally:
        terminate(own)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',type=int)
    p.add_argument('--exclude',type=int)
    p.add_argument('--model',required=True,help='Required GPU model substring')
    p.add_argument('--host',help='Expected short hostname')
    p.add_argument('--start',type=int,default=0,help='Earliest allowed UTC Unix timestamp')
    p.add_argument('--end',type=int,default=float('inf'),help='Stop before this UTC Unix timestamp')
    p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.start>=a.end or not a.model:
        p.error('Invalid model or interval')
    if 'A100' in a.model and (a.gpu is None or not a.host or not a.start or a.end-a.start>86400):
        p.error('Provide a confirmed A100 host, GPU, start and stop within one day')
    if a.command[:1]==['--']:
        a.command=a.command[1:]
    def stop(sig,frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    try:
        return run(a,a.command)
    except KeyboardInterrupt:
        note('INTERRUPTED')
        return INTERRUPTED


if __name__=='__main__':
    sys.exit(main())
