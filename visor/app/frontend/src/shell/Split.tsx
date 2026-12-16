import { Children, Fragment, type ReactNode } from "react";
import { Group, Panel, Separator, useDefaultLayout } from "react-resizable-panels";

/** Resizable row or column of panels. Sizes (percent) are remembered per `id`. */
export function Split({ id, dir = "row", sizes, min = 12, children }: { id: string; dir?: "row" | "col"; sizes: number[]; min?: number; children: ReactNode }) {
  const kids = Children.toArray(children), ids = kids.map((_, i) => `${id}-${i}`);
  const { defaultLayout, onLayoutChanged } = useDefaultLayout({ id: `visor-${id}`, panelIds: ids, storage: localStorage });
  return (
    <Group id={id} orientation={dir === "row" ? "horizontal" : "vertical"} defaultLayout={defaultLayout} onLayoutChanged={onLayoutChanged} className="split">
      {kids.map((k, i) => (
        <Fragment key={ids[i]}>
          {i > 0 && <Separator className={`handle ${dir}`} />}
          <Panel id={ids[i]} defaultSize={`${sizes[i]}%`} minSize={`${min}%`}>{k}</Panel>
        </Fragment>
      ))}
    </Group>
  );
}
