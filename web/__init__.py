from flask import Flask,redirect,session,request
from datetime import timedelta
import os
from werkzeug.utils import secure_filename
from .utils import db
def auth():
    user_info = session.get('user_info')
    if request.path.startswith("/static"):
        return
    if request.path == '/login':
        return
    elif request.path == '/gov':
        if not user_info:
            return redirect("/login")
        if user_info["user_type"] == 1:
            return redirect("/login")
        return
    else:
        if not user_info:
            return redirect("/login")
        return

def create_app():
    app = Flask(__name__)
    app.secret_key = '我tm太帅了'
    app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=1)
    # 音频上传配置
    app.config['UPLOAD_FOLDER'] = 'static/uploads/audio'  # 上传文件保存路径
    app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 最大文件大小50MB
    app.config['ALLOWED_AUDIO_EXTENSIONS'] = {
        'mp3', 'wav', 'ogg', 'flac', 'm4a', 'aac', 'wma'
    }
    # 文本文件上传配置
    app.config['UPLOAD_FOLDER_TEXT'] = 'static/uploads/text'
    app.config['ALLOWED_TEXT_EXTENSIONS'] = {
        'txt', 'md', 'csv', 'json', 'xml', 'log'
    }

    # 视频文件上传配置
    app.config['UPLOAD_FOLDER_VIDEO'] = 'static/uploads/video'
    app.config['MAX_VIDEO_SIZE'] = 200 * 1024 * 1024  # 可选：视频最大200MB
    app.config['ALLOWED_VIDEO_EXTENSIONS'] = {
        'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'
    }

    # 确保上传目录存在
    for folder in [app.config['UPLOAD_FOLDER'],
                   app.config['UPLOAD_FOLDER_TEXT'],
                   app.config['UPLOAD_FOLDER_VIDEO']]:
        if not os.path.exists(folder):
            os.makedirs(folder)
    from .views import account
    from .views import task
    from .views import government
    app.register_blueprint(account.ac)
    app.register_blueprint(task.ts)
    app.register_blueprint(government.go)
    app.before_request(auth)
    return app