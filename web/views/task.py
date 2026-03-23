from flask import Blueprint,render_template,session,redirect,request,url_for,flash
from ..utils import db
from ..utils import redis
from ..utils import worker
from datetime import datetime
from flask import current_app
import os
import uuid
import json
from werkzeug.utils import secure_filename
from pathlib import Path
import threading


ts =  Blueprint('task', __name__)

_worker_running = False
_worker_lock = threading.Lock()

def start_worker_background():
    """在后台线程中启动一次 worker，处理完当前队列所有任务后自动退出"""
    global _worker_running
    with _worker_lock:
        if _worker_running:
            return   # 已有 worker 在运行，不再重复启动
        _worker_running = True

    def run_worker():
        global _worker_running
        try:
            worker.worker()               # 调用 worker（一次性模式）
        finally:
            with _worker_lock:
                _worker_running = False   # worker 运行结束后重置标志

    thread = threading.Thread(target=run_worker, daemon=True)
    thread.start()


def handle_submit_post(user_info):
    """处理提交表单的 POST 请求"""
    # 获取配置
    UPLOAD_FOLDER_AUDIO = current_app.config.get('UPLOAD_FOLDER')
    UPLOAD_FOLDER_TEXT = current_app.config.get('UPLOAD_FOLDER_TEXT')
    UPLOAD_FOLDER_VIDEO = current_app.config.get('UPLOAD_FOLDER_VIDEO')

    ALLOWED_AUDIO = current_app.config.get('ALLOWED_AUDIO_EXTENSIONS', set())
    ALLOWED_TEXT = current_app.config.get('ALLOWED_TEXT_EXTENSIONS', set())
    ALLOWED_VIDEO = current_app.config.get('ALLOWED_VIDEO_EXTENSIONS', set())

    # 将辅助函数定义在函数内部（成为闭包，这样才可访问上面的变量）
    def allowed_file(filename):
        """检查文件扩展名是否允许"""
        ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
        return ext in ALLOWED_AUDIO or ext in ALLOWED_TEXT or ext in ALLOWED_VIDEO

    def generate_unique_filename(original_filename):
        """生成唯一文件名（保留原扩展名）"""
        name, ext = os.path.splitext(original_filename)
        return f"{name}_{uuid.uuid4().hex}{ext}"

    def get_upload_folder(ext):
        """生成文件路径"""
        if ext in ALLOWED_AUDIO:
            return UPLOAD_FOLDER_AUDIO
        elif ext in ALLOWED_TEXT:
            return UPLOAD_FOLDER_TEXT
        elif ext in ALLOWED_VIDEO:
            return UPLOAD_FOLDER_VIDEO
        return None


    put_in = request.form.get('输入内容')
    file_path = None
    # 如果输入内容为空，检查是否有文件上传
    if not put_in:
        if 'file' not in request.files or request.files['file'].filename == '':
            flash("请输入内容或上传文件")
            return redirect('/index/submit')

        file = request.files['file']

        if not allowed_file(file.filename):
            flash("不支持的文件格式")
            return redirect('/index/submit')

        try:
            original_filename = secure_filename(file.filename)
            unique_filename = generate_unique_filename(original_filename)
            ext = file.filename.rsplit('.', 1)[1].lower()
            UPLOAD_FOLDER = get_upload_folder(ext)
            if not UPLOAD_FOLDER:
                flash("不支持的文件格式")
                return redirect('/index/submit')

            os.makedirs(UPLOAD_FOLDER, exist_ok=True)
            file_path = os.path.join(UPLOAD_FOLDER, unique_filename)
            file.save(file_path)

            put_in = file_path
            flash(f"文件上传成功: {original_filename}")

        except Exception as e:
            print(f"文件保存错误: {e}")
            flash("文件保存失败，请重试")
            return redirect('/index/submit')
        #以上为文件上传功能



    if not put_in:
        flash("内容不能为空")
        return redirect('/index/submit')

    task_id = str(uuid.uuid4())
    token = user_info.get("user_token")

    if not token:
        flash("用户信息不完整")
        return redirect('/login')


        #以下写入数据库和redis
    try:
        result = db.execute_sql_all(
            "INSERT INTO task (编号, token, 输入信息, 输出内容, 结果概率) VALUES (%s, %s, %s, %s, %s)",
            (task_id, token, put_in, None, None)
        )
        print(f"数据库插入结果: {result}")
        #写入redis

        if file_path:  # 如果有文件上传
            # 获取绝对路径，确保work.py能找到文件
            absolute_path = os.path.abspath(file_path)

            # 构建任务消息
            task_data = {
                'task_id': task_id,
                'task_type': 'audio_processing',
                'input_type': 'file',  # 标记为文件类型
                'file_path': absolute_path,  # 传递绝对路径
                'original_filename': original_filename,
                'token': token,
                'created_at': datetime.now().isoformat()
            }

            # 如果是文本，直接传递内容
        else:
            task_data = {
                'task_id': task_id,
                'task_type': 'text_processing',
                'input_type': 'text',
                'content': put_in,  # 直接传递文本内容
                'token': token,
                'created_at': datetime.now().isoformat()
            }

            # 将任务数据发送到Redis队列
        try:
            redis.push_queue(json.dumps(task_data))#这里可能出问题！！！！！！！！！！！！！！！好了，已经出完问题了，悲
            print(f"任务已添加到队列: {task_id}")
        except Exception as e:
            print(f"Redis推送失败: {e}")
            flash("任务提交失败，请稍后重试")
            return redirect('/index/submit')


        # 使用 session 存储成功信息
        session['submit_success'] = 1                        #session中包含状态码 1为已经提交等待执行，2为已经完成，0为中间出现问题
        session['submit_task_id'] = task_id

        # 重定向到 GET 请求
        return redirect('/index/submit')

    except Exception as e:
        print(f"数据库插入错误: {e}")

        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"已删除文件: {file_path}")
            except Exception as delete_error:
                print(f"删除文件失败: {delete_error}")

        flash("提交失败，请稍后重试")
        return redirect('/index/submit')

@ts.route('/index/submit', methods=['GET', 'POST'])
def submit():
    user_info = session.get('user_info')

    # 检查用户是否登录
    if not user_info:
        flash("请先登录")
        return redirect(url_for('account.login'))

    # 处理 GET 请求   装模做样在处理，无所谓了，懒得改了
    if request.method == 'GET':
        # 从 session 中获取成功状态和任务ID
        success = session.pop('submit_success', False)
        task_id = session.pop('submit_task_id', None)
        #status作为状态码 1 表示成功提交 等待执行
        return render_template("submit.html",
                               user_info=user_info,
                               status=0 if success else None,
                               task_id=task_id)

        # 处理 POST 请求
    elif request.method == 'POST':
        ret = handle_submit_post(user_info)
        flash("提交成功，等待处理")
        start_worker_background()
        return ret
    else:
        flash("错误")
        return render_template("submit.html")




@ts.route('/index/find', methods=['GET', 'POST'])
def find():
    user_info = session.get('user_info')
    token = user_info["user_token"]
    result_task = db.execute_sql_all("select * from task where token = %s", (token,))
    result_task_error = db.execute_sql_all("select * from error_tasks where token = %s", (token,))
    print(f"token值: {token}")
    print(f"成功任务查询结果类型: {type(result_task)}")
    print(f"成功任务数量: {len(result_task) if result_task else 0}")
    print(f"成功任务内容: {result_task}")
    if not result_task_error and not result_task:
        return redirect("/index/find",error="任务不存在")

    return render_template("find.html",result_task=result_task,result_task_error=result_task_error)

@ts.route('/index', methods=['GET', 'POST'])
def index():
    user_info = session.get('user_info')
    return render_template("index.html", user_info=user_info)