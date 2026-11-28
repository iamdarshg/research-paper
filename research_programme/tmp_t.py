src=open("tests/test_grammar.py",encoding="utf-8").read()
i=src.find("def test_render_is_rotationally_symmetric")
print(src[i-1500:i+1800] if i>0 else "NOT FOUND")
