"""Run the demo app with the webhooks attached: python -m message_agent.server"""
from .channels import register
from .demo_app import app

register(app)

if __name__ == '__main__':
    app.run(port=5000, debug=False)
