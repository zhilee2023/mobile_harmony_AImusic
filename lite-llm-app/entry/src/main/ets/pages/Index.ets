@Entry
@Component
struct Index {
  @StorageProp('d1Report') report: string = ''
  build() {
    Column({ space: 22 }) {
      Text('KIRIN  /  NPU').fontColor('#126654').fontWeight(FontWeight.Bold)
      Text('音乐 D1 解码').fontSize(32).fontWeight(FontWeight.Bold)
      Text('Qwen3 · 0.6B     28 层     Top 250').fontColor('#52616A')
      Text(this.report.length > 0 ? this.report : '等待电脑发送本轮真机结果')
        .fontSize(21).lineHeight(34).padding(20).backgroundColor(Color.White)
        .borderRadius(18).width('100%')
      Text('数据来自 HDC 真机探针。速度只统计 Decode，首个 token 由 Prefill 预测。')
        .fontSize(15).lineHeight(24).fontColor('#52616A')
    }.alignItems(HorizontalAlign.Start).padding(26).width('100%').height('100%').backgroundColor('#EDF5F2')
  }
}
