"""Form-based template authoring; JSON remains the portable storage format."""
import json

from src.check_templates import EXAMPLE, parse_template
from src.scenes import GENERAL, CONSTRUCTION


class TemplateEditor:
    def __init__(self):
        import ipywidgets as w
        self.w = w
        self.rows = []
        self.name = w.Text(description="模板名称", layout=w.Layout(width="95%"))
        self.container = w.VBox()
        self.add = w.Button(description="添加检查")
        self.notice = w.Label()
        self.add.on_click(lambda _: self.add_row())
        self.widget = w.VBox([self.name, self.container, self.add, self.notice])
        self.load(json.dumps(EXAMPLE, ensure_ascii=False))

    def add_row(self, item=None):
        if len(self.rows) >= 8:
            self.notice.value = "每个模板最多 8 条检查。"
            return
        w = self.w
        item = item or {"name": "", "scene": "general", "query": ""}
        name = w.Text(value=item["name"], description="检查名称", layout=w.Layout(width="95%"))
        scene = w.Dropdown(options=[(s.title, s.key) for s in (GENERAL, CONSTRUCTION)], value=item["scene"], description="检查场景")
        query = w.Textarea(value=item["query"], description="查找指令", placeholder="例如：框出所有人", layout=w.Layout(width="95%"))
        hint = w.Label()
        remove = w.Button(description="删除此检查")
        row = {"name": name, "scene": scene, "query": query, "remove": remove}
        row["widget"] = w.VBox([name, scene, query, hint, remove])
        def switched(_=None):
            construction = scene.value == "construction"
            # Preserve the user's text if they switch back to general.
            query.disabled = construction
            query.layout.display = "none" if construction else ""
            hint.value = "使用内置工地穿戴检查。" if construction else "填写完整指令；各条检查不共享追问上下文。"
        scene.observe(switched, names="value")
        switched()
        remove.on_click(lambda _: self.remove_row(row))
        self.rows.append(row)
        self.refresh()

    def remove_row(self, row):
        self.rows.remove(row)
        self.refresh()

    def refresh(self):
        self.container.children = tuple(row["widget"] for row in self.rows)
        self.add.disabled = len(self.rows) >= 8
        self.notice.value = f"已配置 {len(self.rows)} / 8 条检查。"

    def load(self, text):
        data = parse_template(text)  # Invalid imports leave the current form intact.
        self.name.value = data["name"]
        self.rows = []
        for item in data["checks"]:
            self.add_row(item)

    def text(self):
        data = {"version": 1, "name": self.name.value, "checks": [
            {"name": r["name"].value, "scene": r["scene"].value,
             "query": "" if r["scene"].value == "construction" else r["query"].value}
            for r in self.rows]}
        text = json.dumps(data, ensure_ascii=False, indent=2)
        parse_template(text)
        return text

    def set_busy(self, busy):
        self.name.disabled = busy
        self.add.disabled = busy or len(self.rows) >= 8
        for row in self.rows:
            for key in ("name", "scene", "remove"):
                row[key].disabled = busy
            row["query"].disabled = busy or row["scene"].value == "construction"
