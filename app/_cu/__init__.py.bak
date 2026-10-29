# -*- coding: utf-8 -*-
"""app - Ung dung Flask du doan do hai long khach hang."""

from flask import Flask


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024   # chan file/post qua lon

    from .routes import bp
    app.register_blueprint(bp)

    return app
