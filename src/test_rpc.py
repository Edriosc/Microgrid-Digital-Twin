import xmlrpc.client

proxy = xmlrpc.client.ServerProxy(
    "http://localhost:1080"
)

model = "Micro-grid"

try:
    result = proxy.plecs.get(model)
    print("Conexión RPC exitosa")
    print(result)

except Exception as e:
    print("Error de conexión:")
    print(e)