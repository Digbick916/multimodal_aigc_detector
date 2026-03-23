import redis
Pool = redis.ConnectionPool(host='localhost',
                            port=6379,
                            password='123456',
                            encoding='utf-8',
                            max_connections=10,  # 最大数量
                            decode_responses=True,  # 可选，使返回字符串而不是 bytes
                                                        )
redis_conn = redis.Redis(connection_pool=Pool)
def push_queue(value):
    redis_conn.lpush('cccc_task_queue', value)