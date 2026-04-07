import ray
ray.init()

@ray.remote
def hello():
    return "Hello from Ray"

result = ray.get(hello.remote())
print(result)

ray.shutdown()