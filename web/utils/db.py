import pymysql
import uuid
from dbutils.pooled_db import PooledDB
import datetime
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

POOL = PooledDB(
    creator=pymysql,
    maxconnections=10,#最大数量
    mincached=2,#初始启动时，最少有几个
    maxcached=3,#最多闲置数量
    blocking=True,#阻塞等待？
    setsession=[],
    ping=0,
    #以下为数据库配置
    host='localhost',
    user='root',
    password='root',
    database='cccc'
)

def get_db_connection():
    """获取数据库连接"""
    try:
        conn = POOL.connection()
        return conn
    except Exception as e:
        print(f"数据库连接失败: {e}")
        return None

def execute_sql(sql, params=None):
    """
    执行SQL查询
    """
    conn = None
    cursor = None
    try:
        # 获取数据库连接
        conn = get_db_connection()
        if not conn:
            return None

        cursor = conn.cursor()
        # 执行SQL
        if params:
            cursor.execute(sql, params)
        else:
            cursor.execute(sql)

        # 判断是否为SELECT查询
        if sql.strip().lower().startswith('select'):
            result = cursor.fetchone()
        else:
            conn.commit()
            result = cursor.rowcount

        return result

    except Exception as e:
        print(f"SQL执行失败: {e}")
        return None
    finally:
        # 确保关闭游标和连接
        if cursor:
            cursor.close()
        if conn:
            conn.close()
def execute_sql_all(sql, params=None):
    """
    执行SQL查询
    """
    conn = None
    cursor = None
    try:
        # 获取数据库连接
        conn = get_db_connection()
        if not conn:
            return None

        cursor = conn.cursor()
        # 执行SQL
        if params:
            cursor.execute(sql, params)
        else:
            cursor.execute(sql)

        # 判断是否为SELECT查询
        if sql.strip().lower().startswith('select'):
            result = cursor.fetchall()
        else:
            conn.commit()
            result = cursor.rowcount

        return result

    except Exception as e:
        print(f"SQL执行失败: {e}")
        return None
    finally:
        # 确保关闭游标和连接
        if cursor:
            cursor.close()
        if conn:
            conn.close()
def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_unique_filename(original_filename):
    """生成唯一文件名"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    unique_id = str(uuid.uuid4())[:8]
    file_ext = original_filename.rsplit('.', 1)[1].lower() if '.' in original_filename else ''
    return f"file_{timestamp}_{unique_id}.{file_ext}"
