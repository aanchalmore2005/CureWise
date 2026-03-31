# """
# Model Service - Communicates with separate model server
# """
# import requests
# import os

# class ModelService:
#     """Model service that communicates with standalone model server"""
    
#     def __init__(self, server_url='http://127.0.0.1:5001'):
#         self.server_url = server_url
#         self.session = requests.Session()
    
#     def check_health(self):
#         """Check if model server is alive"""
#         try:
#             response = self.session.get(f"{self.server_url}/health", timeout=2)
#             return response.json()
#         except:
#             return {'status': 'unreachable', 'model_loaded': False}
    
#     def predict(self, image_path):
#         """Send image to model server for prediction"""
#         try:
#             with open(image_path, 'rb') as f:
#                 files = {'image': (os.path.basename(image_path), f, 'image/png')}
#                 response = self.session.post(
#                     f"{self.server_url}/predict", 
#                     files=files,
#                     timeout=60  # Longer timeout for model loading
#                 )
#                 return response.json()
#         except requests.exceptions.ConnectionError:
#             return {'success': False, 'error': 'Model server not running'}
#         except Exception as e:
#             return {'success': False, 'error': str(e)}
    
#     def get_status(self):
#         """Get model status"""
#         health = self.check_health()
#         return {
#             'loaded': health.get('model_loaded', False),
#             'loading': health.get('loading', False),
#             'server_status': health.get('status', 'unknown')
#         }

# # Global instance
# model_service = ModelService()