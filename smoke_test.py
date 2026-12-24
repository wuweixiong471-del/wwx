"""Local regression checks. No external AI call or personal study data."""
from tempfile import TemporaryDirectory
from pathlib import Path
from datetime import date
import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import server, database, scoring

class StudyTests(unittest.TestCase):
    def test_local_workflow(self):
        with TemporaryDirectory() as root, patch.object(database,'DB_PATH',Path(root)/'test.db'), patch.object(server,'PACKS_FILE',Path(root)/'packs.json'), TestClient(server.app) as client:
            for path in ['/', '/api/config','/api/dashboard','/api/plan','/api/practice/history']:
                self.assertEqual(client.get(path).status_code,200,path)
            task={'skill':'reading','task':'Review passage 1','date':date.today().isoformat()}
            self.assertTrue(client.post('/api/plan',json=task).is_success)
            self.assertIn(task['task'],client.get('/api/plan').text)

    def test_scores(self):
        for fn in (scoring.score_listening, scoring.score_reading):
            bands = [fn(i)["band"] for i in range(41)]
            self.assertEqual(bands, sorted(bands))
            self.assertEqual((bands[0], bands[-1]), (0,9))
        self.assertEqual(scoring.score_reading(40)['band'],9)
        self.assertEqual(scoring.score_listening(20)['accuracy'],50)
        self.assertEqual(scoring.overall_band(8,8,8,8),8)

if __name__=='__main__':
    unittest.main()
