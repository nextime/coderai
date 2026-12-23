"""POST /v1/completions reaches the handler that serves it. A helper inserted
between the decorator and `completions` took the route: every request was refused
for lacking that helper's arguments."""


def test_the_route_is_the_handler():
    from codai.api import text
    routes = [r for r in text.router.routes if r.path == "/v1/completions"]
    assert [r.endpoint for r in routes] == [text.completions]
