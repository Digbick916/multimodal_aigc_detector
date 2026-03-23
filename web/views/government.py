from flask import Blueprint,render_template,session,redirect,request,url_for,flash
from ..utils import db
from ..utils import redis
import os
import uuid
from werkzeug.utils import secure_filename
go =  Blueprint('government', __name__)

def get_next_user_id():
    """获取下一个可用的用户ID（从3开始自增）"""
    try:
        # 查询当前最大的id
        result = db.execute_sql_all("SELECT TOP 1 id from id order by id DESC",(None,))
        if result:
            max_id = result[0]['id']
        else:
            max_id = 0
        return max(max_id + 1, 3)  # 确保至少从3开始
    except Exception as e:
        print(f"获取下一个用户ID失败: {e}")
        return 4


@go.route('/gov', methods=['GET', 'POST'])
def gov():
        #导航页面
        user_info = session.get('user_info')

        # 检查用户是否登录
        if not user_info:
            flash("请先登录")
            return redirect(url_for('account.login'))

        # 获取统计信息
        users = []
        tasks = []
        try:
            # 修正用户统计：查询 id 表（假设表名为 id，存储用户）
            users = db.execute_sql_all("SELECT * FROM id ORDER BY id", (None,))
            # 修正任务统计：正确查询 task 表
            tasks = db.execute_sql_all("SELECT * FROM task", (None,))  # 注意去掉 "as"
        except Exception as e:
            print(f"获取统计信息失败: {e}")
            # 保持 stats 默认值 0

        return render_template("We_all_know.html",
                               user_info=user_info,
                               users=users,
                               tasks=tasks)


@go.route('/gov/create_user', methods=['GET', 'POST'])
def create_user():
    """创建新用户"""
    user_info = session.get('user_info')

    # 权限检查：确保用户有权限进行此操作
    if not user_info:
        flash("请先登录")
        return redirect(url_for('account.login'))

    if request.method == 'POST':
        # 获取表单数据
        username = request.form.get('name', '').strip()
        user_type = request.form.get('user_type')

        # 验证输入
        if not username:
            flash("请输入用户名")
            return render_template('create_user.html', user_info=user_info)

        if user_type not in ['0', '1']:
            flash("请选择正确的用户类型 (0 或 1)")
            return render_template('create_user.html', user_info=user_info)

        # 检查用户名是否已存在
        try:
            existing_user = db.execute_sql_all(
                "SELECT id FROM id WHERE name = %s",
                (username,)
            )
            if existing_user:
                flash("用户名已存在")
                return render_template('create_user.html', user_info=user_info)
        except Exception as e:
            print(f"检查用户名失败: {e}")
            flash("检查用户名时发生错误")
            return render_template('create_user.html', user_info=user_info)

        # 生成token
        user_token = str(uuid.uuid4())

        # 获取下一个可用的ID
        try:
            next_id = get_next_user_id()

            # 插入数据库

            result = db.execute_sql_all("INSERT INTO id (id, name, token, user_type)VALUES( %s, %s, %s, %s)",(next_id, username, user_token, int(user_type),))

            if result:
                flash(f"用户创建成功！用户名: {username}, Token: {user_token}")

                return render_template('create_user.html',
                                       user_info=user_info)
            else:
                flash("用户创建失败")
                return render_template('create_user.html', user_info=user_info)

        except Exception as e:
            print(f"创建用户失败: {e}")
            flash("创建用户时发生错误")
            return render_template('create_user.html', user_info=user_info)

    # GET请求，显示创建用户表单
    return render_template('create_user.html', user_info=user_info)


@go.route('/gov/delete_user', methods=['GET', 'POST'])
def delete_user():
    """删除用户"""
    user_info = session.get('user_info')

    # 权限检查
    if not user_info:
        flash("请先登录")
        return redirect(url_for('account.login'))

    if request.method == 'POST':
        # 获取要删除的用户名
        username = request.form.get('name', '').strip()

        if not username:
            flash("请输入要删除的用户名")
            return render_template('delete_user.html', user_info=user_info)

        try:
            # 检查用户是否存在
            user_to_delete = db.execute_sql_all(
                "SELECT id, name, token FROM id WHERE name = %s",
                (username,)
            )

            if not user_to_delete:
                flash("用户不存在")
                return render_template('delete_user.html', user_info=user_info)

            # 防止删除当前登录用户（可选）
            current_username = user_info.get('username')
            if username == current_username:
                flash("不能删除当前登录的用户")
                return render_template('delete_user.html', user_info=user_info)

            # 执行删除
            result = db.execute_sql_all(
                "DELETE FROM id WHERE name = %s",
                (username,)
            )

            if result:
                flash(f"用户 '{username}' 删除成功")
                return render_template('user_deleted.html',
                                       user_info=user_info,
                                       deleted_username=username)
            else:
                flash("删除用户失败")
                return render_template('delete_user.html', user_info=user_info)

        except Exception as e:
            print(f"删除用户失败: {e}")
            flash("删除用户时发生错误")
            return render_template('delete_user.html', user_info=user_info)

    # GET请求，显示删除用户表单
    return render_template('delete_user.html', user_info=user_info)
