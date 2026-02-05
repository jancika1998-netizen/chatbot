import sys
import os
import json
import unittest
import tempfile
import shutil

# Add parent directory to path to import app
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, WORKSPACE_DIR

class TestFileEndpoints(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.test_file_name = "test_file_endpoints.py"
        self.test_file_path = os.path.join(WORKSPACE_DIR, self.test_file_name)

        # Ensure workspace exists
        os.makedirs(WORKSPACE_DIR, exist_ok=True)

        # Create a dummy file
        with open(self.test_file_path, "w") as f:
            f.write("print('Hello World')")

    def tearDown(self):
        if os.path.exists(self.test_file_path):
            os.remove(self.test_file_path)

    def test_get_file_content(self):
        response = self.client.get(f'/api/file/content?file_path={self.test_file_path}')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['content'], "print('Hello World')")

    def test_get_file_content_invalid_path(self):
        # Path outside workspace
        outside_path = os.path.abspath(os.path.join(WORKSPACE_DIR, "../outside.txt"))
        response = self.client.get(f'/api/file/content?file_path={outside_path}')
        # Should be 400 or 403 or 404 depending on implementation
        self.assertNotEqual(response.status_code, 200)

    def test_save_file_content(self):
        new_content = "print('Updated Content')"
        response = self.client.post('/api/file/save', data=json.dumps({
            'file_path': self.test_file_path,
            'content': new_content
        }), content_type='application/json')

        self.assertEqual(response.status_code, 200)

        # Verify content on disk
        with open(self.test_file_path, "r") as f:
            content = f.read()
        self.assertEqual(content, new_content)

if __name__ == '__main__':
    unittest.main()
