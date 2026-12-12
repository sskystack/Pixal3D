"""CPU-only tests. Never initialize a GPU to test scheduling rules."""
from types import SimpleNamespace
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import idle_gpu as guard


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.a=SimpleNamespace(host=None,start=0,end=float('inf'),gpu=None,
                               model='4090',exclude=None)
        self.card=('0','GPU-TEST','NVIDIA GeForce RTX 4090','20','0')

    def test_outside_booking(self):
        self.a.start=float('inf')
        with patch.object(guard,'query') as q:
            self.assertEqual(guard.run(self.a,['false']),75)
        q.assert_not_called()

    def test_low_utilization_is_not_enough(self):
        with patch.object(guard,'query',side_effect=[[self.card],[['123']]]), \
                patch('subprocess.Popen') as start:
            self.assertEqual(guard.run(self.a,['false']),75)
        start.assert_not_called()

    def test_refuse_uncertain_or_busy_readings(self):
        for value in [('N/A','0'),('600','0'),('20','70'),('2','N/A')]:
            with patch.object(guard,'query',return_value=[self.card[:3]+value]):
                self.assertFalse(list(guard.candidates(None,'4090')))

    def test_became_busy_before_launch(self):
        with patch.object(guard,'query',side_effect=[[self.card],[],[self.card],[['123']]]), \
                patch('time.sleep'),patch('subprocess.Popen') as start:
            self.assertEqual(guard.run(self.a,['false']),75)
        start.assert_not_called()

    def test_pid_scope(self):
        with patch.object(guard,'processes',return_value={os.getpid()}):
            self.assertFalse(guard.foreign(0,os.getpgrp()))
            self.assertTrue(guard.foreign(0,-2))

    def test_new_process_interrupts_own_group(self):
        with patch.object(guard,'query',return_value=[self.card]),patch('time.sleep'), \
                patch.object(guard,'processes',side_effect=[set(),set(),set(),{os.getpid()}]):
            # The test interpreter stays in its original group and must survive.
            rc=guard.run(self.a,[sys.executable,'-c',
                'import signal,time;signal.signal(signal.SIGINT,signal.SIG_DFL);time.sleep(30)'])
        self.assertEqual(rc,75)

    def test_only_a_single_gpu_visible(self):
        with patch.object(guard,'query',return_value=[self.card]),patch('time.sleep'), \
                patch.object(guard,'processes',return_value=set()):
            self.assertEqual(guard.run(self.a,[sys.executable,'-c',
                'import os;assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and '
                'os.environ["MC_REQUIRE_IDLE"]=="1"']),0)


if __name__=='__main__':
    unittest.main()
