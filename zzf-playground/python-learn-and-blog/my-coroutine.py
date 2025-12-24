import asyncio

async def my_coroutine(name):
    print(f"{name} my_coroutine started")
    await asyncio.sleep(5)  # 依然是5秒等待，但两个协程同时等
    print(f"{name} my_coroutine finished")

async def main():
    print("main started")
    
    # 关键：用 create_task() 启动两个并发任务（立刻加入事件循环）
    task1 = asyncio.create_task(my_coroutine("my_coroutine1"))
    task2 = asyncio.create_task(my_coroutine("my_coroutine2"))
    
    # 等待两个任务都完成（但它们已经在后台并发跑了）
    await task1
    await task2
    
    print("main finished")

asyncio.run(main())