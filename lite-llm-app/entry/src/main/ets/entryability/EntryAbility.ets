import { UIAbility, Want } from '@kit.AbilityKit';
import { window } from '@kit.ArkUI';

export default class EntryAbility extends UIAbility {
  onCreate(want: Want): void { this.acceptReport(want); }
  onNewWant(want: Want): void { this.acceptReport(want); }
  private acceptReport(want: Want): void {
    const data = want.parameters?.['d1Report'];
    if (typeof data === 'string' && data.length < 512) {
      AppStorage.setOrCreate<string>('d1Report', data);
    }
  }
  onWindowStageCreate(stage: window.WindowStage): void { stage.loadContent('pages/Index'); }
}
