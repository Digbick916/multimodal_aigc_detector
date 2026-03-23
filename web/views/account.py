from flask import Blueprint,render_template,request, jsonify,redirect,session

ac =  Blueprint('account', __name__)

@ac.route('/login',methods=['GET','POST'])
def login():
    try:
        from ..utils import db
        print(f"成功导入 db: {db}")
    except ImportError as e:
        print(f"导入 db 失败: {e}")
    if request.method == 'GET':
        return render_template("login.html")
    #获取用户名和token
    name=request.form.get("name")
    token=request.form.get("token")
    if not name:
        return render_template("login.html",error="用户名无效")
    if not token:
        return render_template("login.html",error="token无效")
    #连接数据库并且核验
    result1 = db.execute_sql("SELECT user_type FROM id WHERE token = %s AND name = %s", (token,name,))
    if not result1:
        return render_template("login.html",error="用户名或token错误")
    else:
        #核验用户类型
        user_type = result1[0]
        if user_type == 0:
            session["user_info"] = {"user_name":name, "user_token":token,"user_type":user_type}
            return redirect("/gov")
        else:
            session["user_info"] = {"user_name":name, "user_token":token,"user_type": user_type}
            return redirect("/index")
@ac.route('/logout')
def logout():
    # 清除session中用户信息，或者完全清空session
    session.clear()
    return redirect('/login')