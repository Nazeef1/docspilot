# Routing

Routes map an HTTP method and a path to a handler function.

## Path parameters {#path-parameters}

Declare a path parameter with curly braces, for example `/users/{user_id}`. The value is passed to the
handler as the `user_id` argument and converted to the annotated type.

```python
@app.get("/users/{user_id}")
def get_user(user_id: int):
    return {"user_id": user_id}
```

## Query parameters {#query-parameters}

Function arguments that are not part of the path are read from the query string. Give an argument a
default value of `None` to make the query parameter optional.
