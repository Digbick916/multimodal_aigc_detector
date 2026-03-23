import json
import os
import time
from ..utils import db
from ..utils import redis

def process_core_algorithm(task_id,input_type, data):#核心算法接口函数

    if input_type == 'file':
        # 音频处理算法
        from voice_inteference import TTSDetector
        detector = TTSDetector(
            model_path='./voice_models/lcnn_best.pth',
            config_path='voice_config.yaml'
        )

        # 测试单个文件
        result = detector.predict(data)
        print(f"预测: {'TTS语音' if result['is_tts'] else '真实语音'}")
        print(f"置信度: {result['confidence']:.2%}")
        print(f"概率分布 - 真实: {result['real_prob']:.4f}, TTS: {result['tts_prob']:.4f}")
        print(f"处理音频文件: {data}")
        return {
            'output_content': f'预测: {'TTS语音' if result['is_tts'] else '真实语音'}',
            'probability': float(result['confidence']),
            'task_id': task_id
        }
    else:
        # 文本处理算法
        # TODO: 在这里实现你的文本处理逻辑
        from text_inteference import BertInterface
        model = BertInterface()
        result = model.predict(data)
        result['task_id'] = task_id
        print(f"处理文本: {data[:50]}...")
        return result
        # 注意！！！！！！！
        # result 传回来的时候至少要包含以下内容
        # {
        # output_content（输出内容）:xxxxxxxx
        # probability(结果概率):xxxxxxxxx
        # task_id（编号）:xxxxxxxx
        # }

def update_database(task_id, result):
    """更新数据库"""
    try:
        print(task_id)
        state=result.get('state')
        output_content=result.get('output_content')
        probability=result.get('probability')
        task_id=result.get('task_id')
        if not state:
            print(f"无效的任务类型: {state}")
            return False
        #执行SQL，用f—string拼了一下表名
        sql = f"UPDATE {state} SET 输出内容 = %s, 结果概率 = %s WHERE 编号 = %s"
        affected = db.execute_sql(sql, (output_content, probability, task_id))
        if affected:  # 假设成功时返回受影响行数（非零）
            print(f"数据库更新成功: {task_id}")
            return True
        else:
            print(f"数据库更新失败（未找到记录）: {task_id}")
            return False
    except Exception as e:
        print(f"数据库更新失败: {e}")
        return False




def worker():
    """工作者主循环"""
    print("工作者进程启动...")
    # 从队列获取任务
    w_redis_conn = redis.redis_conn

    while True:
        try:
            if w_redis_conn.llen('cccc_task_queue') == 0:
                print("队列为空，工作者进程退出")
                break  # 立即中断循环
            task_json_pr = w_redis_conn.brpop('cccc_task_queue', timeout=30)
            key, value = task_json_pr  # 解包元组
            task = json.loads(value)
            if not task:
                print("未取到任务，工作者进程退出")
                break  # 立即中断循环


            # 解析任务
            task_id = task.get('task_id')
            input_type = task.get('input_type')#这里好像有错  目前来看没问题

            #查看是文件还是文字
            if input_type == 'file':
                input_data = task.get('file_path')
            else:
                input_data = task.get('content')

            print(f"处理任务: {task_id}")

            # 调用核心算法
            result = process_core_algorithm(task_id,input_type, input_data)

            # 更新数据库
            update_database(task_id, result)

            # 任务完成
            print(f"任务完成: {task_id}")

        except KeyboardInterrupt:
            print("\n工作者进程手动停止")
            break
        except Exception as e:
            print(f"处理异常: {e}")
            break