from contextlib import contextmanager

@contextmanager
def safe_divide():
    print('进入safe_divide')
    try:
        yield
    except ZeroDivisionError:
        print('捕获到除零错误')
    finally:
        print('退出safe_divide')

with safe_divide() as safe_divide_result:
    print(5/0)
    print(safe_divide_result)