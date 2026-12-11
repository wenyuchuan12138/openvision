from src.spatial_analyzer import STATUS_TEXT


def build_summary_report(report, mode, prompt, spatial_report):
    lines = ["==========检测摘要============", f"检测模式:{mode}",
             f"检测提示词:{prompt}", f"图片尺寸:{report.get('image_width')} x {report.get('image_height')}",
             f"检测目标总数：{report['total_objects']}"]
    lines += [f"{source}: {count} 个" for source, count in report.get("source_counts", {}).items()]
    if mode == "工地安全检测" and spatial_report is not None:
        lines.append(f"检测到人员：{spatial_report['total_persons']} 人")
        for kind, name in [("helmet", "安全帽"), ("vest", "反光背心")]:
            lines.append(f"{name}：已佩戴 {spatial_report['worn_'+kind+'_count']} 人；"
                         f"明确未佩戴 {spatial_report['missing_'+kind+'_person_count']} 人；"
                         f"无法判断 {spatial_report['unknown_'+kind+'_person_count']} 人")
        total = 2 * spatial_report["total_persons"]
        unknown = sum(spatial_report[f"unknown_{kind}_person_count"] for kind in ("helmet", "vest"))
        if total:
            lines.append(f"穿戴判定覆盖率：{(total-unknown)/total:.0%}（{total-unknown}/{total} 项有判定）")
        lines.append("本图识别准确率：未评估（需要人工标注并核对漏检和误检）。")
        for person in spatial_report["person_results"]:
            lines.append(f"人员 {person['person_id']}：安全帽 {STATUS_TEXT[person['helmet_status']]}；"
                         f"背心 {STATUS_TEXT[person['vest_status']]}")
        if not spatial_report["total_persons"]:
            lines.append("未检测到人员，无法判断。")
        lines.append("无法判断表示证据不足或冲突，不等于未佩戴。")
    else:
        lines += [f"{label}: {count}" for label, count in report.get("label_counts", {}).items()]
    lines.append("结果用于辅助复核，需结合原图检查遮挡与误检。")
    return "\n".join(lines)
